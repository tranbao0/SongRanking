import inspect
import json
import math
import os
import time
import concurrent.futures
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from render import encoding, shorts_hook, shorts_intro, song_section, studio_audio
from render.sponsorblock import extract_video_id
from render.heatmap import CLIP_DURATION
from render.overlay import (
    format_header_date, format_header_month_year, is_vertical_stack, load_style, rank_ladder_applies,
)
from render.encoding import (
    SongPiece, describe_render_backend, detect_render_backend, resolve_encode_workers,
    download_song, encode_song, encode_transition, concatenate_clips, _log,
    cached_clip, ensure_raw_quality, read_raw_window, write_raw_window, probe_height,
)
from render.chart_state import (
    DATA_FILE, load_history, songs_from_search, pre_fetch_all,
    determine_badges, save_run_state, load_songs, clean_csv_titles, without_baseline,
    songs_from_csv, load_thumbnail_hero,
)
from shared import config, render_meta, shutdown
from shared.cache_cleanup import is_render_intermediate_name
from shared.title_cleaner import (
    format_bilingual_name,
    has_uncleaned_metadata,
    needs_latin_name,
    normalize_chart_artists,
    require_finished_credits,
)

_DEFAULT_START = "00:01:00"
_DEFAULT_END   = "00:01:15"

DEFAULT_VIDEO_FADE_IN = 0.35
DEFAULT_VIDEO_FADE_OUT = 0.50
DEFAULT_AUDIO_FADE_IN = 0.50
DEFAULT_AUDIO_FADE_OUT = 0.75

CLIPS_DIR = str(config.CLIPS_DIR)
STYLE_FILE = str(config.STYLE_FILE)

_BADGE_LABELS = {
    "new_entry":        "NEW ENTRY",
    "re_entry":         "RE-ENTRY",
    "highest_increase": "HIGHEST INCREASE",
    "highest_jump":     "HIGHEST JUMP",
    "":                 "",
}


def _select_backend():
    from shared.youtube_api import batch_fetch_metadata, search_kpop

    if config.youtube_api_key():
        print("[backend] YouTube Data API v3 with yt-dlp fallback")
    else:
        print("[backend] yt-dlp (no YOUTUBE_API_KEY set)")
    return batch_fetch_metadata, search_kpop


def pick_clip(*args, **kwargs):
    from render.heatmap import pick_clip as pick
    return pick(*args, **kwargs)


def _fmt_secs(s):
    m, s = divmod(s, 60)
    return f"{int(m)}m {s:.1f}s" if m else f"{s:.1f}s"


def _avg(times):
    return sum(times) / len(times) if times else 0.0


def _cleanup_render_intermediates(clips_dir: str, assembly_songs: list[SongPiece]) -> tuple[int, int]:
    clips_root = Path(clips_dir).resolve()
    raw_root = Path(encoding.RAW_CACHE_DIR).resolve()
    if clips_root == raw_root:
        return 0, 0

    candidates: list[str] = []
    if os.path.isdir(clips_dir):
        try:
            entries = sorted(os.listdir(clips_dir))
        except OSError as err:
            print(f"WARNING - Could not list intermediates in {clips_dir}: {err}")
            entries = []
        for entry in entries:
            if is_render_intermediate_name(entry):
                candidates.append(os.path.join(clips_dir, entry))

    for piece in assembly_songs:
        for path_str in (piece.video_path, piece.transition_after):
            if not path_str:
                continue
            path = Path(path_str)
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved.parent == clips_root and is_render_intermediate_name(path.name):
                candidates.append(str(path))

    seen: set[Path] = set()
    removed_count = 0
    removed_bytes = 0
    for path_str in candidates:
        try:
            resolved = Path(path_str).resolve()
        except OSError:
            continue
        if resolved in seen or resolved.parent != clips_root or resolved.parent == raw_root:
            continue
        seen.add(resolved)
        if not os.path.isfile(path_str):
            continue
        try:
            size = os.path.getsize(path_str)
            os.remove(path_str)
        except OSError as err:
            print(f"WARNING - Could not remove intermediate {path_str}: {err}")
            continue
        removed_count += 1
        removed_bytes += size

    return removed_count, removed_bytes


def _cap_window(start, end, max_duration=CLIP_DURATION):
    """Clamp `(start, end)` so its span never exceeds `max_duration` seconds."""
    try:
        start_s = encoding._parse_time_to_seconds(str(start))
        end_s = encoding._parse_time_to_seconds(str(end))
    except ValueError:
        return start, end, False
    if end_s - start_s > max_duration + 0.05:
        return f"{start_s:.2f}", f"{start_s + max_duration:.2f}", True
    return start, end, False


def _parse_window_range(start, end):
    """Parse `(start, end)` into a positive float interval, or None if invalid."""
    try:
        start_s = encoding._parse_time_to_seconds(str(start))
        end_s = encoding._parse_time_to_seconds(str(end))
    except ValueError:
        return None
    if end_s > start_s:
        return (start_s, end_s)
    return None


def _supports_extra_excluded(fn):
    target = getattr(fn, "side_effect", None)
    check_fn = target if callable(target) else fn
    try:
        sig = inspect.signature(check_fn)
    except (TypeError, ValueError):
        return False
    return (
        "extra_excluded" in sig.parameters
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )


def _call_pick_clip(url, extra_excluded=()):
    if extra_excluded and _supports_extra_excluded(pick_clip):
        return pick_clip(url, extra_excluded=list(extra_excluded))
    return pick_clip(url)


def _clip_failure_reason(path):
    """Return a short reason string when an existing file fails song-section checks, else None."""
    if not path or not os.path.isfile(path):
        return None
    ev = song_section.evaluate_song_clip(path, duration=CLIP_DURATION)
    if ev and ev.passed:
        return None
    if ev and ev.reasons:
        return ", ".join(ev.reasons)
    return "non-song audio"


def _chart_for_csv(csv_file) -> tuple[str, int | None] | None:
    """Return the chart name and release year when csv_file is a defined chart's state CSV."""
    if not csv_file:
        return None
    path = Path(csv_file).resolve()
    if path.parent != config.CHARTS_DIR.resolve() or path.suffix.lower() != ".csv":
        return None
    from charts import chart_name_for_csv_stem, load_definition
    name, year = chart_name_for_csv_stem(path.stem)
    try:
        load_definition(name, release_year=year)
    except ValueError:
        return None
    return name, year


def _entry_slot(song) -> tuple[str, str, str, str]:
    """Identity and slot of a ranked entry: video URL, rank, chart year, and year rank."""
    return tuple(str(song.get(key) or "") for key in ("url", "rank", "chart_year", "year_rank"))


def _entry_label(song) -> str:
    year = f" ({song['chart_year']} #{song.get('year_rank', '')})" if song.get("chart_year") else ""
    return f"rank {song.get('rank', '?')}{year} {song.get('title', '')} by {song.get('artist', '')}"


def _lineup_faults(intended, assembled, reasons) -> list[str]:
    """
    Every way the assembled songs differ from the intended ranked lineup,
    both in playback order. `reasons` maps a rank to why its entry failed.
    """
    intended_slots = [_entry_slot(song) for song in intended]
    assembled_slots = [_entry_slot(song) for song in assembled]
    have = Counter(assembled_slots)
    faults = [
        f"{_entry_label(song)}: {reasons.get(song['rank'], 'not assembled')}"
        for song, slot in zip(intended, intended_slots) if slot not in have
    ]
    faults += [
        f"{_entry_label(song)}: not in the intended lineup"
        for song, slot in zip(assembled, assembled_slots) if slot not in intended_slots
    ]
    urls = Counter(slot[0] for slot in assembled_slots)
    faults += [
        f"{_entry_label(song)}: video appears {urls[slot[0]]} times"
        for song, slot in zip(assembled, assembled_slots) if urls[slot[0]] > 1
    ]
    if not faults and assembled_slots != intended_slots:
        slot = next(i for i, pair in enumerate(zip(intended_slots, assembled_slots)) if pair[0] != pair[1])
        faults.append(f"{_entry_label(assembled[slot])}: plays in slot {slot + 1}, out of order")
    return faults


def _require_complete_lineup(faults) -> None:
    if faults:
        details = "\n".join(f"  {fault}" for fault in faults)
        raise RuntimeError(
            "Ranked lineup is incomplete. The compilation, render metadata, thumbnail "
            f"and CSV keep their last good versions:\n{details}"
        )


def _year_card_years(playing) -> dict[int, str]:
    """
    Rank -> chart year of each song that opens a year with a year card, for
    songs in playback order. The first song opens with the cold-open intro.
    """
    from charts import chart_year_starts
    return {playing[index]["rank"]: year for index, year in chart_year_starts(playing) if index > 0}


def _load_offline(csv_path, limit, label, active_only=False):
    """
    Read `csv_path` and use its own last-saved columns as this run's
    metadata - see songs_from_csv for why. Shared by csv mode's --offline
    flag and chart mode's automatic fallback so there's exactly one
    offline-render code path instead of two that could drift apart.
    """
    songs = songs_from_csv(csv_path)
    for song in songs:
        if (
            song.get("title_cleaned") == "true"
            and not has_uncleaned_metadata(song.get("title", ""), song.get("artist", ""), cleaned=True)
        ):
            song["title"] = format_bilingual_name(song.get("title", ""), is_title=True)
            song["artist"] = format_bilingual_name(song.get("artist", ""), is_title=False)
    normalize_chart_artists(songs, only_cleaned=True)
    if active_only:
        songs = [s for s in songs if (s.get("rank") or "").strip()]
        songs.sort(key=lambda s: int(s["rank"]))
    if limit:
        if not active_only:
            songs.sort(key=lambda s: int(s.get("rank") or 9999))
        songs = songs[:limit]
        print(f"  Using top {limit} {label} from {csv_path}.\n")
    return songs


def _pending_titles_cache_path(csv_path) -> Path:
    run_slug = os.path.splitext(os.path.basename(csv_path))[0]
    return Path(CLIPS_DIR) / run_slug / ".pending_titles.json"


def _load_pending_titles(csv_path) -> dict[str, dict[str, str]]:
    try:
        pending = json.loads(_pending_titles_cache_path(csv_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return pending if isinstance(pending, dict) else {}


def _save_pending_titles(csv_path, pending_titles, songs) -> None:
    merged = dict(pending_titles)
    for song in songs:
        if song.get("url") and song.get("title_cleaned") == "true":
            merged[song["url"]] = {
                "title": song["title"], "artist": song["artist"], "title_cleaned": "true",
            }
    if merged:
        path = _pending_titles_cache_path(csv_path)
        tmp_path = path.with_suffix(".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, path)
        except OSError as exc:
            print(f"WARNING - Could not save cleaned titles to {path}: {exc}")


def _shared_cleaned_titles(include_act_rows) -> dict[str, list[tuple[bool, str, dict]]]:
    """
    Cleaned rows of every saved chart CSV by video id, as (reviewed, file name,
    row), best source first: charts with `reviewed_titles: true` in
    data/charts.yaml, then the rest, each group in file name order. A
    release-year CSV (<name>-<year>.csv) belongs to its chart.
    """
    from charts import chart_name_for_csv_stem, reviewed_title_charts
    reviewed_charts = reviewed_title_charts()

    def is_reviewed(path: Path) -> bool:
        return path.stem in reviewed_charts or chart_name_for_csv_stem(path.stem)[0] in reviewed_charts

    shared: dict[str, list[tuple[bool, str, dict]]] = {}
    chart_csvs = sorted(Path(config.CHARTS_DIR).glob("*.csv"), key=lambda path: (not is_reviewed(path), path.name))
    for chart_csv in chart_csvs:
        reviewed = is_reviewed(chart_csv)
        for row in load_songs(chart_csv):
            video_id = extract_video_id(row.get("url"))
            if video_id and row.get("title_cleaned") == "true" and (include_act_rows or not row.get("act")):
                shared.setdefault(video_id, []).append((reviewed, chart_csv.name, row))
    return shared


def _credit_text(entry: dict) -> str:
    artist = format_bilingual_name(entry.get("artist") or "", is_title=False)
    return f"{artist} - {format_bilingual_name(entry.get('title') or '', is_title=True)}"


def _report_title_conflicts(songs, shared_titles) -> None:
    """Print one line for each video of this run whose chart CSVs disagree on its cleaned title or artist."""
    for song in songs:
        video_id = extract_video_id(song["url"])
        variants: dict[str, list[str]] = {}
        for _, source, row in shared_titles.get(video_id, ()):
            variants.setdefault(_credit_text(row), []).append(source)
        if len(variants) > 1:
            listed = " | ".join(f"{', '.join(sources)}: {text!r}" for text, sources in variants.items())
            print(f"  Title conflict for {video_id}: {listed}; using {_credit_text(song)!r}")


def _songs_needing_title_cleanup(songs, csv_path, pending_titles, *, include_act_rows) -> list[dict]:
    """
    Give each song an already cleaned title and artist where one is known,
    and return the songs that still need Gemini. Sources, first match wins:
    this chart's CSV row, reviewed chart CSVs by video id, this chart's
    pending titles, then every other saved chart CSV by video id, so one
    video gets one title on every chart. Act chart rows hold the act in
    `artist`, so only act charts reuse them.
    """
    cached_rows = {row["url"]: row for row in load_songs(csv_path)} if os.path.exists(csv_path) else {}
    shared_titles = _shared_cleaned_titles(include_act_rows)

    pending_cleanup = []
    for song in songs:
        cached = cached_rows.get(song["url"])
        if cached:
            dirty_metadata = has_uncleaned_metadata(
                cached["title"], cached["artist"],
                raw_title=song.get("_raw_title") or None, cleaned=cached["title_cleaned"] == "true",
            )
            if not dirty_metadata:
                cached_title = format_bilingual_name(cached["title"], is_title=True)
                cached_artist = format_bilingual_name(cached["artist"], is_title=False)
                missing_name = (
                    needs_latin_name(cached_title)
                    or needs_latin_name(cached_artist, is_title=False)
                )
                was_cleaned = cached["title_cleaned"] == "true"
                if was_cleaned or missing_name:
                    song["title"], song["artist"] = cached_title, cached_artist
                if was_cleaned and not missing_name:
                    song["title_cleaned"] = "true"
                    continue
        shared = shared_titles.get(extract_video_id(song["url"]), ())
        known = [
            *(row for reviewed, _, row in shared if reviewed),
            pending_titles.get(song["url"]),
            *(row for reviewed, _, row in shared if not reviewed),
        ]
        for entry in known:
            if not isinstance(entry, dict) or entry.get("title_cleaned") != "true":
                continue
            title, artist = entry.get("title"), entry.get("artist")
            if (isinstance(title, str) and isinstance(artist, str)
                    and not has_uncleaned_metadata(
                        title, artist, raw_title=song.get("_raw_title") or None, cleaned=True,
                    )):
                title = format_bilingual_name(title, is_title=True)
                artist = format_bilingual_name(artist, is_title=False)
                if not needs_latin_name(title) and not needs_latin_name(artist, is_title=False):
                    song["title"], song["artist"] = title, artist
                    song["title_cleaned"] = "true"
                    break
        else:
            pending_cleanup.append(song)
    _report_title_conflicts(songs, shared_titles)
    return pending_cleanup


def _filter_songs_for_target_date(songs: list[dict], target_day) -> list[dict]:
    if target_day is None:
        return songs
    expected_dot = target_day.strftime("%Y.%m.%d")
    expected_iso = target_day.isoformat()
    filtered = []
    for song in songs:
        raw = str(
            song.get("release_date")
            or song.get("_meta", {}).get("release_date")
            or ""
        ).strip()[:10]
        if raw in (expected_dot, expected_iso):
            filtered.append(song)
    return filtered


def _filter_songs_for_published_window(
    songs: list[dict],
    end_day: date | None,
    days: int | None,
) -> list[dict]:
    if end_day is None:
        return songs
    start_day = end_day - timedelta(days=days - 1) if days is not None else None
    filtered = []
    for song in songs:
        raw = str(
            song.get("release_date")
            or song.get("_meta", {}).get("release_date")
            or ""
        ).strip()[:10].replace(".", "-")
        try:
            song_day = date.fromisoformat(raw)
        except ValueError:
            continue
        if song_day <= end_day and (start_day is None or song_day >= start_day):
            filtered.append(song)
    return filtered


def _resolve_style(style_path, definition):
    chosen_style = style_path if style_path is not None else (definition.get("style") if definition else None)
    if chosen_style:
        from charts import resolve_style_path
        resolved_style_path = str(resolve_style_path(chosen_style, default_style=STYLE_FILE))
    else:
        resolved_style_path = STYLE_FILE
    return load_style(resolved_style_path)


def _save_act_chart_without_template(songs, csv_path, definition, style_path, history,
                                     batch_fetch_metadata, views_delta_days, debut=False):
    """
    Act charts render only with their own overlay template. Without it,
    save and print a freshly computed ranking (`history` is set), then stop
    before any download. A ranking loaded from the CSV stays as saved.
    """
    from charts import resolve_style_path
    style_name = style_path if style_path is not None else definition.get("style")
    if style_name and resolve_style_path(style_name, default_style=STYLE_FILE).is_file():
        return
    if history is not None:
        songs = pre_fetch_all(songs, batch_fetch_metadata, views_delta_days=views_delta_days, preserve_order=True)
        determine_badges(songs, history=history)
        save_run_state(songs, csv_path, views_delta_days=views_delta_days, debut=debut)
        _pending_titles_cache_path(csv_path).unlink(missing_ok=True)
        print("Act chart rankings:")
        for s in songs:
            change = s["_rank_change"] or "(new)"
            print(f"  {s['rank']:>3}. {s['act']} {change} - debut {s['debut_year'] or '?'}, "
                  f"{s['releases']} releases, "
                  f"{s['_meta']['views']:,} views, peak {s['peak']} - featuring {s['title']}")
    raise ValueError(
        f"Act chart {definition['name']!r} has no overlay template "
        f"{style_name or '(set style in data/charts.yaml)'}; the ranking is saved in {csv_path} without a video."
    )


def run_pipeline(search=None, limit=None, no_filter=False,
                  download_workers=config.DEFAULT_DOWNLOAD_WORKERS, encode_workers=None, clean_titles=False,
                  chart_name=None, csv_file=None, offline=False,
                  style_path=None, clip_duration=None, header_title=None,
                  target_date=None, bookends=None, *, allow_incomplete_date: bool = False,
                  segment_cache=True, release_year=None, render_backend="auto", debut=False,
                  intro_title=None):
    """
    K-pop song ranking video generator. Programmatic entry point - the CLI
    (run.py) parses args and calls this directly. `render_backend` is "auto",
    "cpu", or a name from encoding.RENDER_BACKENDS; `encode_workers` None
    sizes the encode pool from the chosen backend and CPU cores. `debut`
    renders a first episode: the saved CSV's comparison fields are ignored, so
    the chart has no movement, view gains, or badges, each peak is its rank, and
    each song has 1 month on charts. `intro_title` replaces the chart's
    intro_title for 9:16 Shorts, as one string to wrap or a list of lines.
    """
    if clean_titles:
        clean_csv_titles(DATA_FILE)
        return

    batch_fetch_metadata, search_fn = _select_backend()
    # How long the CSV retains a fixed views baseline for the overlay
    # "views gained" delta. Set per chart in data/charts.yaml
    # (views_delta_days); None means rewrite the baseline every run.
    views_delta_days = None
    ranked = True
    definition = None
    resolved_target_date = None
    csv_only_rebuild = False

    if not chart_name and not search and csv_file:
        matched_chart = _chart_for_csv(csv_file)
        if matched_chart:
            chart_name, release_year = matched_chart
            offline = True
            csv_only_rebuild = target_date is None

    history = None
    if chart_name:
        from charts import chart_csv_path, compute_chart, load_definition, resolve_chart_target_date
        from shared.title_cleaner import clean_titles as clean_titles_fn
        definition = load_definition(chart_name, release_year=release_year)
        csv_path = chart_csv_path(chart_name, definition)
        resolved_target_date = resolve_chart_target_date(
            definition, target_date, allow_incomplete_date=allow_incomplete_date,
        )
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        views_delta_days = definition.get("views_delta_days")
        ranked = definition.get("ranked", True)

        target_date_only = bool(definition.get("target_date_only", False))
        published_within_days = None if csv_only_rebuild else definition.get("published_within_days")
        filter_published_window = (
            definition.get("completed_days_only")
            or (published_within_days is not None and target_date is not None)
        )
        if filter_published_window:
            if published_within_days is None:
                window_label = f"on or before {resolved_target_date.isoformat()}"
            else:
                start_day = resolved_target_date - timedelta(days=published_within_days - 1)
                window_label = f"within {start_day.isoformat()}..{resolved_target_date.isoformat()}"

        def _load_cached_songs(by_target_date):
            date_filtered = by_target_date or filter_published_window
            songs = _load_offline(csv_path, None if date_filtered else limit, "songs", active_only=True)
            if by_target_date:
                songs = _filter_songs_for_target_date(songs, resolved_target_date)
                empty_msg = f"Cached {csv_path} has no songs matching {resolved_target_date.isoformat()}. Exiting."
            elif filter_published_window:
                songs = _filter_songs_for_published_window(songs, resolved_target_date, published_within_days)
                empty_msg = f"Cached {csv_path} has no songs {window_label}. Exiting."
            else:
                empty_msg = f"No active songs in {csv_path}. Exiting."
            if not songs:
                print(empty_msg)
                return None
            return songs[:limit] if date_filtered and limit else songs

        if offline:
            songs = _load_cached_songs(target_date_only and not csv_only_rebuild)
            if songs is None:
                return
        else:
            print(f'Computing chart "{chart_name}"...\n')
            try:
                compute_kwargs = {"limit": limit, "verify_live": True}
                if target_date is not None or definition.get("completed_days_only"):
                    compute_kwargs["target_date"] = resolved_target_date
                if allow_incomplete_date:
                    compute_kwargs["allow_incomplete_date"] = True
                if release_year is not None:
                    compute_kwargs["release_year"] = release_year
                results = compute_chart(chart_name, **compute_kwargs)
            except Exception as e:
                if shutdown.requested():
                    raise
                # compute_chart's registry/view-refresh step is the one thing
                # in this branch that depends on the outside world (YouTube
                # API quota/key, network) - anything else going wrong here is
                # a real bug that should still surface. Falling back to the
                # last-saved csv_path rather than aborting means a dead API
                # key doesn't block re-rendering a chart whose data hasn't
                # changed since the last successful run.
                if not os.path.exists(csv_path):
                    print(f"Chart computation failed ({e}) and no cached {csv_path} exists to fall back to. Exiting.")
                    return
                print(f"Chart computation failed ({e})")
                print(f"  Falling back to the last-saved {csv_path} instead of aborting.\n")
                songs = _load_cached_songs(target_date_only)
                if songs is None:
                    return
            else:
                if not results:
                    if target_date_only and resolved_target_date is not None:
                        print(
                            f"No qualifying releases for {chart_name} on "
                            f"{resolved_target_date.isoformat()}. Skipping render."
                        )
                    else:
                        print("Chart produced no results (registry empty for this genre - run `sync` first?). Exiting.")
                    return
                history = load_history(csv_path, debut=debut)
                songs   = songs_from_search(results, history)

                pending_titles = _load_pending_titles(csv_path)
                pending_cleanup = _songs_needing_title_cleanup(
                    songs, csv_path, pending_titles, include_act_rows=definition.get("entity") == "act",
                )

                if pending_cleanup:
                    print(f"Cleaning up titles via Gemini for {len(pending_cleanup)} song(s)...")
                    clean_titles_fn(pending_cleanup)
                    normalize_chart_artists(songs, only_cleaned=True)
                    _save_pending_titles(csv_path, pending_titles, songs)
                else:
                    normalize_chart_artists(songs, only_cleaned=True)
                    print("Reusing cleaned titles for all songs on this chart.\n")
        if definition.get("entity") == "act":
            for song in songs:
                song["artist"] = song["act"]
            _save_act_chart_without_template(
                songs, csv_path, definition, style_path, history, batch_fetch_metadata, views_delta_days,
                debut=debut,
            )
    elif search:
        csv_path = DATA_FILE
        from shared.title_cleaner import clean_titles as clean_titles_fn
        search_limit = limit or 20
        print(f'Searching YouTube: "{search}" (fetching top {search_limit})...\n')
        results = search_fn(search, limit=search_limit, filter_mv=not no_filter)
        if not results:
            print("No search results returned. Exiting.")
            return
        history = load_history(csv_path, debut=debut)
        songs   = songs_from_search(results, history)
        pending_cleanup = _songs_needing_title_cleanup(songs, csv_path, {}, include_act_rows=False)
        if pending_cleanup:
            print(f"Cleaning up titles via AI for {len(pending_cleanup)} song(s)...")
            clean_titles_fn(pending_cleanup)

        # Merge in any CSV songs that weren't returned by the search
        if os.path.exists(csv_path):
            csv_songs   = load_songs(csv_path)
            search_urls = {s["url"] for s in songs}
            extra       = [s for s in csv_songs if s["url"] not in search_urls]
            if extra:
                print(f"  Merging {len(extra)} existing CSV song(s) into ranking.\n")
                songs = songs + extra
        normalize_chart_artists(songs, only_cleaned=True)
    else:
        csv_path = csv_file or DATA_FILE
        if offline:
            songs = _load_offline(csv_path, limit, "songs")
        else:
            songs = load_songs(csv_path)
            normalize_chart_artists(songs, only_cleaned=True)
            if limit:
                songs.sort(key=lambda s: int(s.get("rank") or 9999))
                songs = songs[:limit]
                print(f"  Using top {limit} songs from {csv_path}.\n")

    require_finished_credits(songs, source=csv_path)

    style = _resolve_style(style_path, definition)
    vertical_stack = is_vertical_stack(style)
    from render import bookends as bookends_mod
    bookends_enabled = bookends_mod.is_bookends_enabled(style, override=bookends)
    bookends_cfg = bookends_mod.get_bookends_config(style)

    effective_clip_duration = definition.get("clip_duration") if definition else None
    if effective_clip_duration is None:
        effective_clip_duration = CLIP_DURATION
    if clip_duration is not None:
        effective_clip_duration = float(clip_duration)
        if effective_clip_duration <= 0:
            raise ValueError(f"clip_duration must be positive: {effective_clip_duration!r}")

    resolved_header_title = (
        header_title
        if header_title is not None
        else (definition.get("header_title") if definition else None)
    )
    resolved_header_subtitle = definition.get("header_subtitle") if definition else None
    resolved_intro_title = (
        intro_title
        if intro_title is not None
        else (definition.get("intro_title") if definition else None)
    )

    # Segments, transitions, and the final compilation for this run all land
    # in their own subfolder, named after the CSV they're tied to (a chart's
    # own data/charts/<name>.csv, or data/songs.csv for csv/search runs) -
    # so different charts' encoded output never mixes in one flat directory.
    # Raw clips are the one exception: they live in encoding.RAW_CACHE_DIR,
    # shared across every run, since the same video is the same clip
    # regardless of which chart it's being rendered for.
    run_slug = os.path.splitext(os.path.basename(csv_path))[0]
    clips_dir = os.path.join(CLIPS_DIR, run_slug)
    os.makedirs(clips_dir, exist_ok=True)

    if debut:
        songs = [without_baseline(song) for song in songs]
    # Ranked lineups, and year marathons that rank inside each year, render
    # every selected entry once or publish nothing.
    complete_lineup = ranked or any(song.get("chart_year") for song in songs)
    selected = list(songs)
    songs = pre_fetch_all(
        songs, batch_fetch_metadata,
        views_delta_days=views_delta_days,
        preserve_order=bool(chart_name),
        ranked=ranked,
    )
    if complete_lineup:
        kept = Counter(song["url"] for song in songs)
        dropped = []
        for song in selected:
            if kept[song["url"]]:
                kept[song["url"]] -= 1
            else:
                dropped.append(f"{_entry_label(song)}: metadata fetch failed")
        _require_complete_lineup(dropped)
    if ranked:
        if history is None:
            history = load_history(csv_path, debut=debut)
        determine_badges(songs, history=history)

    if not ranked:
        print("Chart order:")
        for s in songs:
            print(f"  {s['rank']}. {s['title']} - {s['_meta']['views']:,} views ({s['_meta']['release_date']})")
    else:
        print("Chart rankings:" if chart_name else "Rankings by view count:")
        for s in songs:
            gained     = s["_views_gained"]
            change     = s["_rank_change"]
            badge      = _BADGE_LABELS.get(s["_entry_type"], "")
            gained_str = f"  (+{gained:,} gained)" if gained is not None else ""
            change_str = f" {change}" if change else " (new)"
            badge_str  = f"  [{badge}]" if badge else ""
            print(f"  Rank {s['rank']}{change_str}: {s['title']} - {s['_meta']['views']:,} views{gained_str}{badge_str}")
    print()

    playback_order = (
        definition.get("playback_order", "reverse")
        if definition else "reverse"
    )
    countdown = list(songs) if playback_order == "forward" else list(reversed(songs))
    n = len(countdown)
    # The year chart's early clips are often 4:3, so their sides get a blurred backdrop.
    narrow_kwargs = (
        {"narrow_backdrop": True}
        if not vertical_stack and any(song.get("chart_year") for song in countdown) else {}
    )
    rank_to_index = {s["rank"]: i for i, s in enumerate(countdown)}
    intended_lineup = [dict(song) for song in countdown]

    def _rank_ladder(lineup):
        """Ranked Short rank ladder entries for `lineup` in play order, or None when it has no ladder."""
        if not (ranked and vertical_stack and rank_ladder_applies(style, len(lineup))):
            return None
        return tuple((int(s["rank"]), s.get("artist") or "", s.get("title") or "") for s in lineup)
    t_pipeline_start = time.monotonic()

    codec = detect_render_backend(render_backend)
    encode_workers = resolve_encode_workers(encode_workers, codec)
    print(f"[encoder] {describe_render_backend(codec)}, {encode_workers} encode workers\n")

    transition_cfg      = style.get("transition", {})
    video_transition     = transition_cfg.get("video_type", "fade")
    transition_duration  = transition_cfg.get("duration", 1.0)
    outro_transition_duration = float(bookends_cfg["outro_transition_duration"]) if bookends_enabled else 0.0
    final_tail_trim = outro_transition_duration if bookends_enabled else 0.0
    # A Short's style can drop the cold-open intro and set its own edge fades (its cold_open block).
    shorts_with_intro = vertical_stack and shorts_intro.opens_with_intro(style)
    cold_open_cfg = (style.get("cold_open") or {}) if vertical_stack else {}
    if bookends_enabled:
        edge_video_fade_in = float(bookends_cfg["video_fade_in"])
        edge_video_fade_out = 0.0
        edge_audio_fade_in = float(bookends_cfg["audio_fade_in"])
        edge_audio_fade_out = 0.0
    else:
        edge_video_fade_in = float(cold_open_cfg.get("video_fade_in", DEFAULT_VIDEO_FADE_IN))
        edge_video_fade_out = float(cold_open_cfg.get("video_fade_out", DEFAULT_VIDEO_FADE_OUT))
        edge_audio_fade_in = float(cold_open_cfg.get(
            "audio_fade_in", shorts_intro.AUDIO_FADE_IN if vertical_stack else DEFAULT_AUDIO_FADE_IN,
        ))
        edge_audio_fade_out = float(cold_open_cfg.get("audio_fade_out", DEFAULT_AUDIO_FADE_OUT))
    cw  = style.get("canvas", {}).get("width", 1920)
    ch  = style.get("canvas", {}).get("height", 1080)
    fps = style.get("canvas", {}).get("fps", 30)
    # Floor for raw-clip upgrades: at least MIN_RAW_HEIGHT, and never below
    # the active video frame height (canvas height in landscape, video_frame
    # height in vertical_stack so 1920px canvas height does not force 4K upgrades).
    target_video_height = int(style.get("video_frame", {}).get("height", 608)) if vertical_stack else ch
    min_raw_height = max(encoding.MIN_RAW_HEIGHT, target_video_height)
    header_date = intro_date = None
    if vertical_stack:
        if (style.get("header") or {}).get("date_format") == "month_year":
            header_date = intro_date = format_header_month_year(resolved_target_date)
        else:
            release_dates = [s["_meta"]["release_date"] for s in songs]
            header_date = format_header_date(release_dates, fallback_date=resolved_target_date)
            intro_date = format_header_date(release_dates, fallback_date=resolved_target_date, with_year=True)
    shorter_output = effective_clip_duration < CLIP_DURATION

    def _maybe_pair_studio_audio(song, clip_path, clip_start, *, intro=False):
        """Pair `clip_path`, which starts at `clip_start` in the song's video, with studio audio."""
        if not studio_audio.should_pair_studio_audio(song):
            return clip_path
        if not clip_path or not os.path.isfile(clip_path):
            return clip_path
        prefix = "studio_intro_raw" if intro else "studio_raw"
        out_path = os.path.join(clips_dir, f"{prefix}_rank{song['rank']}.mp4")
        hint_offset_s = None
        if clip_start not in (None, ""):
            try:
                hint_offset_s = encoding._parse_time_to_seconds(str(clip_start))
            except ValueError:
                hint_offset_s = None
        return studio_audio.pair_clip_with_studio_audio(
            song,
            clip_path,
            out_path,
            offline=offline,
            hint_offset_s=hint_offset_s,
        )

    def _audible_clip(song, raw_clip):
        """Pair `raw_clip` as it will render and return it with the reason its audio fails, or None."""
        # The saved window holds the clip's real start, after any silence shift.
        window = read_raw_window(raw_clip) if raw_clip else None
        clip_start = window[0] if window else song.get("start")
        clip = _maybe_pair_studio_audio(song, raw_clip, clip_start)
        return clip, _clip_failure_reason(clip)

    def _download(song):
        if shutdown.requested():
            raise RuntimeError("stopped by user (Ctrl+C)")
        t0 = time.monotonic()
        start = song.get("start") or _DEFAULT_START
        end   = song.get("end")   or _DEFAULT_END
        is_default_window = (start == _DEFAULT_START and end == _DEFAULT_END)
        excluded_windows: list[tuple[float, float]] = []

        cached = cached_clip(song["url"])
        if cached:
            paired_clip, failure_reason = _audible_clip(song, cached)
            if failure_reason is None:
                window = read_raw_window(cached)
                requested = _parse_window_range(start, end)
                # A saved output window can be shorter than the shared raw clip.
                preserve_window = shorter_output or (
                    requested is not None and requested[1] - requested[0] < CLIP_DURATION - 0.05
                )
                raw_window = window if preserve_window or is_default_window else (start, end)

                raw_clip = cached
                if raw_window:
                    raw_start, raw_end = raw_window
                    song_start, song_end, _ = _cap_window(raw_start, raw_end, effective_clip_duration)
                    song["start"], song["end"] = song_start, song_end
                    _log(f"  [rank {song['rank']}] Using cached clip ({song_start}-{song_end})")
                    if preserve_window:
                        raw_range = _parse_window_range(raw_start, raw_end)
                        can_upgrade = (
                            raw_range is not None
                            and abs(raw_range[1] - raw_range[0] - CLIP_DURATION) <= 0.05
                        )
                    else:
                        raw_start, raw_end, capped = _cap_window(raw_start, raw_end)
                        if capped:
                            write_raw_window(cached, raw_start, raw_end)
                        can_upgrade = True
                    if can_upgrade:
                        raw_clip = ensure_raw_quality(
                            song["rank"], song["url"], raw_start, raw_end, cached,
                            min_height=min_raw_height,
                        )
                else:
                    height = probe_height(cached)
                    if height is not None and height < min_raw_height:
                        _log(
                            f"  [rank {song['rank']}] Using cached clip "
                            f"({height}p < {min_raw_height}p, no saved window - "
                            "delete raw to re-pick / upgrade)"
                        )
                    else:
                        _log(f"  [rank {song['rank']}] Using cached clip")
                    if shorter_output:
                        song["start"], song["end"], _ = _cap_window(start, end, effective_clip_duration)
                paired_clip, failure_reason = _audible_clip(song, raw_clip)
                if failure_reason is None:
                    original_raw_by_rank[song["rank"]] = raw_clip
                    dl_times[song["rank"]] = time.monotonic() - t0
                    return paired_clip
                cached = raw_clip

            _log(
                f"  [rank {song['rank']}] Cached clip failed song-section check "
                f"({failure_reason}) - re-picking..."
            )
            saved_window = read_raw_window(cached)
            failed_window = _parse_window_range(*saved_window) if saved_window else None
            if failed_window is not None and failed_window not in excluded_windows:
                excluded_windows.append(failed_window)
            if os.path.isfile(cached):
                encoding._remove_raw_variant(cached)
                encoding.remove_orphaned_raw_sidecars(cached)
            picked_start, picked_end = _call_pick_clip(song["url"], extra_excluded=excluded_windows)
            start = f"{picked_start:.2f}"
            end = f"{picked_end:.2f}"
            song["start"] = start
            song["end"] = end
            _log(f"  [rank {song['rank']}] Picked clip at {picked_start:.1f}s-{picked_end:.1f}s")
        elif is_default_window:
            picked_start, picked_end = _call_pick_clip(song["url"])
            start = f"{picked_start:.2f}"
            end = f"{picked_end:.2f}"
            song["start"] = start
            song["end"] = end
            _log(f"  [rank {song['rank']}] Picked clip at {picked_start:.1f}s-{picked_end:.1f}s")
        else:
            requested = _parse_window_range(start, end)
            if requested and abs(requested[1] - requested[0] - CLIP_DURATION) > 0.05:
                start, end = f"{requested[0]:.2f}", f"{requested[0] + CLIP_DURATION:.2f}"
                song["start"], song["end"] = start, end

        download_error = None
        raw_clip = None
        try:
            raw_clip = download_song(
                song["rank"], song["url"], start=start, end=end,
                min_height=min_raw_height,
            )
        except RuntimeError as error:
            if shutdown.requested():
                raise
            download_error = error

        paired_clip, failure_reason = (
            (None, None) if download_error is not None else _audible_clip(song, raw_clip)
        )
        if download_error is not None or failure_reason is not None:
            reason_text = str(download_error) if download_error is not None else failure_reason
            if raw_clip is not None:
                encoding._remove_raw_variant(raw_clip)
                encoding.remove_orphaned_raw_sidecars(raw_clip)
            failed_window = _parse_window_range(start, end)
            if failed_window is not None and failed_window not in excluded_windows:
                excluded_windows.append(failed_window)
            picked_start, picked_end = _call_pick_clip(song["url"], extra_excluded=excluded_windows)
            new_start = f"{picked_start:.2f}"
            new_end = f"{picked_end:.2f}"
            if download_error is not None and _parse_window_range(new_start, new_end) == failed_window:
                raise download_error
            _log(
                f"  [rank {song['rank']}] Downloaded clip failed ({reason_text}) - "
                f"retrying at {picked_start:.1f}s-{picked_end:.1f}s..."
            )
            start, end = new_start, new_end
            song["start"] = start
            song["end"] = end
            raw_clip = download_song(
                song["rank"], song["url"], start=start, end=end,
                min_height=min_raw_height,
            )
            paired_clip, final_reason = _audible_clip(song, raw_clip)
            if final_reason is not None:
                encoding._remove_raw_variant(raw_clip)
                encoding.remove_orphaned_raw_sidecars(raw_clip)
                raise RuntimeError(f"clip failed song-section check ({final_reason})")
        if shorter_output:
            raw_start, raw_end = read_raw_window(raw_clip) or (start, end)
            song["start"], song["end"], _ = _cap_window(
                raw_start, raw_end, effective_clip_duration,
            )
        original_raw_by_rank[song["rank"]] = raw_clip
        dl_times[song["rank"]] = time.monotonic() - t0
        return paired_clip

    def _clip_start_seconds(song, raw_clip):
        """Where `raw_clip` starts in the song's video, from its saved window."""
        saved_window = read_raw_window(raw_clip)
        raw_start_str = saved_window[0] if saved_window else (song.get("start") or _DEFAULT_START)
        try:
            return encoding._parse_time_to_seconds(str(raw_start_str))
        except ValueError:
            return 0.0

    def _download_lead_in(song, start, end):
        """
        Download `[start, end]` seconds of the song's video into this run's
        folder, apart from the shared raw cache, and pair it with studio audio.
        Returns the clip, or None when the download fails.
        """
        rank = song["rank"]
        ext_path = os.path.join(clips_dir, f"intro_raw_rank{rank}.mp4")
        try:
            clip = encoding.download_extended_clip(
                rank, song["url"],
                f"{start:.2f}", f"{end:.2f}",
                ext_path,
                min_height=min_raw_height,
            )
            return _maybe_pair_studio_audio(song, clip, start, intro=True)
        except RuntimeError as err:
            if shutdown.requested():
                raise
            _log(f"  [rank {rank}] Extended intro download failed ({err}); using cached clip.")
            return None

    def _prepare_first_song_intro(song, cached_raw_clip, tail_trim, *, fallback_raw=None):
        """
        Extend Song #0 with its pre-chorus lead-in, or fit the cold-open intro
        onto the cached clip when the lead-in download fails, snap its exit
        to the local beat drop, and render the transparent RGBA intro overlay.
        Returns `(active_raw, intro_mov, intro_frames, pre_roll, song_max_dur, chapter_extra_dur)`.
        """
        rank = song["rank"]
        intro_target = float(bookends_cfg["intro_duration"])
        min_pre_roll = float(bookends_cfg["min_pre_roll"])
        snap_window = float(bookends_cfg["beat_snap_window"])

        start_chorus = _clip_start_seconds(song, cached_raw_clip)
        active_raw = fallback_raw or cached_raw_clip
        extended_downloaded = False
        if start_chorus >= min_pre_roll:
            intro_start = max(0.0, start_chorus - intro_target)
            ext_end = start_chorus + effective_clip_duration
        else:
            intro_start = 0.0
            ext_end = max(
                start_chorus + effective_clip_duration,
                min_pre_roll + effective_clip_duration,
            )
        extended = _download_lead_in(song, intro_start, ext_end)
        if extended:
            active_raw, extended_downloaded = extended, True

        actual_dur = encoding._cached_duration(active_raw)
        if actual_dur is None:
            return active_raw, None, 0, 0.0, effective_clip_duration, 0.0

        bar_in_dur = float(transition_cfg.get("overlay_duration", 0.7))
        bar_out_dur = float(transition_cfg.get("overlay_exit_duration", bar_in_dur))
        max_safe_pre = max(0.0, actual_dur - tail_trim - (bar_in_dur + bar_out_dur + 0.5))

        if extended_downloaded:
            extra_available = max(0.0, actual_dur - effective_clip_duration)
            if start_chorus < min_pre_roll:
                nominal_pre = min(intro_target, max(min_pre_roll, extra_available))
            else:
                nominal_pre = min(intro_target, extra_available)
            nominal_pre = min(nominal_pre, max_safe_pre)
        else:
            nominal_pre = min(intro_target, max_safe_pre)

        if nominal_pre < 0.5:
            return active_raw, None, 0, 0.0, effective_clip_duration, 0.0

        pre_roll = bookends_mod.snap_intro_to_beat_drop(
            active_raw,
            nominal_pre,
            window_s=snap_window,
            fps=fps,
            min_pre_roll=max(0.5, nominal_pre - snap_window),
            max_pre_roll=max_safe_pre,
        )

        from render.thumbnail import DEFAULT_FONT_PATH, resolve_chart_copy
        copy_obj = resolve_chart_copy(
            chart_name or run_slug,
            songs,
            reference_date=resolved_target_date,
            allow_incomplete_date=allow_incomplete_date,
        )
        intro_mov_path = os.path.join(clips_dir, f"intro_rank{rank}.mov")
        _, intro_frames = bookends_mod.render_intro_animation(
            copy_obj,
            intro_mov_path,
            cw=cw,
            ch=ch,
            fps=fps,
            duration=pre_roll,
            font_path=style.get("font_bold") or DEFAULT_FONT_PATH,
            channel_name=bookends_cfg["channel_name"],
            slab_alpha_left=bookends_cfg["intro_slab_alpha_left"],
            slab_alpha_right=bookends_cfg["intro_slab_alpha_right"],
        )
        effective_pre_roll = intro_frames / float(fps)
        song_max_dur = (
            effective_clip_duration + effective_pre_roll
            if extended_downloaded
            else effective_clip_duration
        )
        chapter_extra_dur = max(0.0, min(actual_dur, song_max_dur) - effective_clip_duration)
        return active_raw, intro_mov_path, intro_frames, effective_pre_roll, song_max_dur, chapter_extra_dur

    def _prepare_shorts_lead_in(song, cached_raw_clip, song_count, *, fallback_raw):
        """
        Extend Clip 1 of a Short with up to shorts_intro.PRE_ROLL seconds before
        its chorus, as far as the Short's runtime budget and the video's start
        allow, for the cold-open intro to play over.
        Returns `(active_raw, pre_roll, song_max_dur)`; `pre_roll` is whole frames.
        """
        active_raw = fallback_raw or cached_raw_clip
        budget = shorts_intro.pre_roll_budget(song_count, effective_clip_duration, transition_duration)
        start_chorus = _clip_start_seconds(song, cached_raw_clip)
        lead_start = max(0.0, start_chorus - budget)

        def _no_lead_in(reason):
            _log(f"  WARNING: Rank {song['rank']} has no intro lead-in ({reason}); the intro plays over the chorus.")
            return active_raw, 0.0, effective_clip_duration

        if budget < 1.0 / fps:
            return _no_lead_in("the Short has no runtime left for it")
        if start_chorus - lead_start < 1.0 / fps:
            return _no_lead_in("its clip starts at the start of the video")
        extended = _download_lead_in(song, lead_start, start_chorus + effective_clip_duration)
        if not extended:
            return _no_lead_in("the lead-in download failed")
        actual_dur = encoding._cached_duration(extended)
        if actual_dur is None:
            return _no_lead_in("the lead-in clip has no readable duration")
        pre = min(start_chorus - lead_start, actual_dur - effective_clip_duration)
        pre = math.floor(pre * fps + 1e-6) / fps
        if pre <= 0.0:
            return _no_lead_in("the lead-in clip is no longer than the chorus clip")
        return extended, pre, effective_clip_duration + pre

    def _prepare_year_card(song, cached_raw_clip, year, head_trim, *, fallback_raw):
        """
        Extend a year's first song with a lead-in before its chorus, as long as
        its head trim plus the year card where the video allows, and render
        the year card that plays over the start of its segment. The bar
        enters as the card ends, on the chorus when the lead-in is whole.
        Returns `(active_raw, card_mov, card_frames, song_max_dur)`.
        """
        from render.thumbnail import DEFAULT_FONT_PATH
        card_mov, card_frames = bookends_mod.render_year_card_animation(
            year,
            os.path.join(clips_dir, f"intro_year_rank{song['rank']}.mov"),
            cw=cw,
            ch=ch,
            fps=fps,
            font_path=style.get("font_bold") or DEFAULT_FONT_PATH,
            slab_alpha_left=bookends_cfg["intro_slab_alpha_left"],
            slab_alpha_right=bookends_cfg["intro_slab_alpha_right"],
        )
        lead_target = (round(head_trim * fps) + card_frames) / fps
        start_chorus = _clip_start_seconds(song, cached_raw_clip)
        lead_start = max(0.0, start_chorus - lead_target)
        if start_chorus - lead_start >= 1.0 / fps:
            extended = _download_lead_in(song, lead_start, start_chorus + effective_clip_duration)
            actual_dur = encoding._cached_duration(extended) if extended else None
            if actual_dur is not None:
                pre = min(start_chorus - lead_start, actual_dur - effective_clip_duration)
                pre = math.floor(pre * fps + 1e-6) / fps
                if pre > 0.0:
                    return extended, str(card_mov), card_frames, effective_clip_duration + pre
        _log(f"  [rank {song['rank']}] No lead-in before the chorus; the {year} card plays over the chorus.")
        return fallback_raw, str(card_mov), card_frames, effective_clip_duration

    def _shorts_intro_state(pre_roll):
        """`intro_state_by_rank` entry: `(intro_frames, intro_overlay_s, chapter_extra_s)`."""
        if not shorts_with_intro:
            return 0, 0.0, 0.0
        return shorts_intro.chrome_frames(fps), shorts_intro.INTRO_DURATION, pre_roll

    def _encode(
        song, raw_clip, head_trim, tail_trim, item_index=None, total_items=None,
        max_duration=None, intro_mov=None, intro_frames=0,
        video_fade_in_duration=0.0, video_fade_out_duration=0.0, with_shorts_intro=False,
        rank_ladder=None, ladder_extra=None,
    ):
        if shutdown.requested():
            raise RuntimeError("stopped by user (Ctrl+C)")
        meta       = song["_meta"]
        entry_type = song["_entry_type"]
        peak       = song.get("peak", song["rank"])
        t0 = time.monotonic()
        extra_encode_kwargs = {}
        if vertical_stack:
            extra_encode_kwargs = {
                "item_index": item_index,
                "total_items": total_items,
                "header_title": resolved_header_title,
                "header_date": header_date,
            }
            if resolved_header_subtitle is not None:
                extra_encode_kwargs["header_subtitle"] = resolved_header_subtitle
            if rank_ladder is not None:
                extra_encode_kwargs["rank_ladder"] = rank_ladder
                if ladder_extra:
                    extra_encode_kwargs["ladder_extra"] = ladder_extra
            if with_shorts_intro:
                extra_encode_kwargs["shorts_intro"] = shorts_intro.intro_copy(
                    ranked=ranked,
                    total_items=total_items,
                    intro_date=intro_date,
                    header_title=resolved_header_title,
                    header_subtitle=resolved_header_subtitle,
                    intro_title=resolved_intro_title,
                )
        else:
            if intro_mov:
                extra_encode_kwargs["intro_mov"] = intro_mov
                extra_encode_kwargs["intro_frames"] = intro_frames
        if (ranked or song.get("chart_year")) and song.get("view_sources"):
            extra_encode_kwargs["view_sources"] = song["view_sources"]
        if song.get("chart_year"):
            extra_encode_kwargs["chart_year"] = song["chart_year"]
            extra_encode_kwargs["year_rank"] = song["year_rank"]
        extra_encode_kwargs.update(narrow_kwargs)
        if ranked and song.get("views_label"):
            extra_encode_kwargs["views_label"] = song["views_label"]
        act = None
        if song.get("act"):
            act = {
                "name": song["act"],
                "featured_title": song["title"],
                "debut_year": int(song["debut_year"]) if song.get("debut_year") else None,
                "songs": int(song["releases"]),
            }
        if video_fade_in_duration:
            extra_encode_kwargs["video_fade_in_duration"] = video_fade_in_duration
        if video_fade_out_duration:
            extra_encode_kwargs["video_fade_out_duration"] = video_fade_out_duration
        try:
            result = encode_song(
                style, raw_clip,
                rank=song["rank"], title=song["title"], artist=song["artist"],
                peak=peak, entry_type=entry_type,
                views=meta["views"], release_date=meta["release_date"],
                months_on_chart=song.get("_months_on_chart", ""),
                views_gained=song["_views_gained"],
                rank_change=song["_rank_change"],
                codec=codec, head_trim=head_trim, tail_trim=tail_trim,
                clips_dir=clips_dir, ranked=ranked, act=act, use_cache=segment_cache,
                max_duration=effective_clip_duration if max_duration is None else max_duration,
                **extra_encode_kwargs,
            )
        finally:
            if intro_mov and os.path.exists(intro_mov):
                try:
                    os.remove(intro_mov)
                except OSError:
                    pass
        enc_times[song["rank"]] = time.monotonic() - t0
        encoded_song_by_rank[song["rank"]] = dict(song)
        return result

    # Two independently-sized pools connected by a pipeline: as each download
    # finishes it's immediately handed to the encode pool, so encoding for
    # earlier songs overlaps with downloading of later ones. Initial clip
    # trims use each song's position in `countdown` so encoding starts
    # immediately; any boundary clip whose neighbor fails is repaired after
    # encoding completes.
    completed_by_rank, raw_by_rank, trims_by_rank, fades_by_rank, counter_by_rank, failed = {}, {}, {}, {}, {}, []
    ladder_by_rank = {}
    planned_ladder = _rank_ladder(countdown)
    shorts_hook_active = (
        not bookends_enabled
        and shorts_hook.hook_teaser_applies(style, countdown, ranked=ranked)
    )
    planned_hook_song = shorts_hook.select_hook_song(countdown, style=style) if shorts_hook_active else None
    planned_hook_rank = int(planned_hook_song["rank"]) if planned_hook_song is not None else None
    hook_total_dur, hook_trans_dur, _, _ = shorts_hook.hook_timing(style) if shorts_hook_active else (0.0, 0.0, 0.0, 0.0)
    hook_loop_dur = shorts_hook.loop_transition_duration(style) if shorts_hook_active else 0.0
    countdown_ladder_extra = (
        shorts_hook.countdown_ladder_extra(planned_hook_rank, style)
        if shorts_hook_active and planned_hook_rank is not None else None
    )
    hook_raw_by_rank = {}
    original_raw_by_rank, song_max_duration_by_rank, intro_state_by_rank = {}, {}, {}
    year_cards = {} if vertical_stack else _year_card_years(countdown)
    card_by_rank, chorus_raw_by_rank = {}, {}
    encoded_song_by_rank, failure_by_rank = {}, {}
    dl_times, enc_times, trans_times = {}, {}, {}
    dl_done = enc_done = 0
    dl_stage_start = time.monotonic()
    enc_stage_start = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=download_workers) as dl_pool, \
         concurrent.futures.ThreadPoolExecutor(max_workers=encode_workers) as enc_pool:

        download_futures = {dl_pool.submit(_download, song): song for song in countdown}
        encode_futures = {}

        for future in concurrent.futures.as_completed(download_futures):
            song = download_futures[future]
            try:
                raw_clip = future.result()
            except RuntimeError as e:
                _log(f"  ERROR: Rank {song['rank']} ({song['title']}) - {e}\n")
                failed.append((song["rank"], song["title"]))
                failure_by_rank[song["rank"]] = str(e)
                continue
            dl_done += 1
            _log(f"  [rank {song['rank']}] Downloaded in {dl_times[song['rank']]:.1f}s ({dl_done}/{n})")
            orig_raw = original_raw_by_rank.get(song["rank"], raw_clip)
            original_raw_by_rank[song["rank"]] = orig_raw
            chorus_raw_by_rank[song["rank"]] = raw_clip
            idx = rank_to_index[song["rank"]]
            first_head_trim = hook_trans_dur if shorts_hook_active else 0.0
            planned_final_tail_trim = hook_loop_dur if shorts_hook_active else final_tail_trim
            head_trim = first_head_trim if idx == 0 else transition_duration
            tail_trim = planned_final_tail_trim if idx == n - 1 else transition_duration
            active_raw = raw_clip
            if shorts_hook_active and planned_hook_rank is not None and int(song["rank"]) == planned_hook_rank:
                hook_seg_path = os.path.join(clips_dir, f"raw_rank{song['rank']}_hook.mp4")
                second_seg_path = os.path.join(clips_dir, f"raw_rank{song['rank']}_countdown.mp4")
                h_clip, active_raw = shorts_hook.split_hook_and_countdown(
                    orig_raw, hook_seg_path, second_seg_path,
                    hook_total_dur=hook_total_dur,
                    clip_duration=effective_clip_duration,
                )
                hook_raw_by_rank[song["rank"]] = h_clip
            song_max_dur = effective_clip_duration
            intro_mov = None
            intro_frames = 0
            video_fade_in = 0.0 if shorts_hook_active else (edge_video_fade_in if idx == 0 else 0.0)
            video_fade_out = edge_video_fade_out if idx == n - 1 else 0.0
            if vertical_stack and idx == 0:
                pre_roll_s = 0.0
                if shorts_with_intro:
                    try:
                        active_raw, pre_roll_s, song_max_dur = _prepare_shorts_lead_in(
                            song, orig_raw, n, fallback_raw=raw_clip,
                        )
                    except RuntimeError as e:
                        _log(f"  WARNING: Rank {song['rank']} intro lead-in failed ({e}); starting on the chorus.")
                intro_state_by_rank[song["rank"]] = _shorts_intro_state(pre_roll_s)
            elif bookends_enabled and idx == 0:
                try:
                    (
                        active_raw, intro_mov, intro_frames,
                        pre_roll_s, song_max_dur, chapter_extra_s,
                    ) = _prepare_first_song_intro(song, orig_raw, tail_trim, fallback_raw=raw_clip)
                    if intro_mov and intro_frames > 0:
                        intro_state_by_rank[song["rank"]] = (intro_frames, pre_roll_s, chapter_extra_s)
                except RuntimeError as e:
                    _log(f"  WARNING: Rank {song['rank']} intro setup failed ({e}); continuing without intro.")
                    active_raw = raw_clip
                    song_max_dur = effective_clip_duration
                    intro_mov = None
                    intro_frames = 0
            elif song["rank"] in year_cards:
                year = year_cards[song["rank"]]
                try:
                    active_raw, intro_mov, intro_frames, song_max_dur = _prepare_year_card(
                        song, orig_raw, year, head_trim, fallback_raw=raw_clip,
                    )
                    card_by_rank[song["rank"]] = year
                except RuntimeError as e:
                    _log(f"  WARNING: Rank {song['rank']} year card failed ({e}); continuing without it.")
            raw_by_rank[song["rank"]] = active_raw
            song_max_duration_by_rank[song["rank"]] = song_max_dur
            trims_by_rank[song["rank"]] = (head_trim, tail_trim)
            fades_by_rank[song["rank"]] = (video_fade_in, video_fade_out)
            item_index = idx + 1
            counter_by_rank[song["rank"]] = (item_index, n)
            ladder_by_rank[song["rank"]] = (planned_ladder, countdown_ladder_extra)
            if enc_stage_start is None:
                enc_stage_start = time.monotonic()
            encode_future = enc_pool.submit(
                _encode, song, active_raw, head_trim, tail_trim, item_index, n,
                song_max_dur, intro_mov, intro_frames, video_fade_in, video_fade_out,
                shorts_with_intro and idx == 0, planned_ladder, countdown_ladder_extra,
            )
            encode_futures[encode_future] = song
        dl_stage_end = time.monotonic()

        for future in concurrent.futures.as_completed(encode_futures):
            song = encode_futures[future]
            try:
                completed_by_rank[song["rank"]] = future.result()  # seg_clip path
            except RuntimeError as e:
                _log(f"  ERROR: Rank {song['rank']} ({song['title']}) - {e}\n")
                failed.append((song["rank"], song["title"]))
                failure_by_rank[song["rank"]] = str(e)
                continue
            enc_done += 1
            _log(f"  [rank {song['rank']}] Encoded in {enc_times[song['rank']]:.1f}s ({enc_done}/{len(encode_futures)})")
    if shutdown.requested():
        print("Stopped by user (Ctrl+C) - skipping transitions, compilation, and state save.")
        return

    def _assembled_songs(playing):
        return [encoded_song_by_rank[song["rank"]] for song in playing]

    if complete_lineup and failed:
        _require_complete_lineup(_lineup_faults(
            intended_lineup, _assembled_songs(s for s in countdown if s["rank"] in completed_by_rank), failure_by_rank,
        ))

    # Repair outer boundary trims (and vertical progress counters / intro) to match
    # the surviving sequence when any song failed download or encode.
    while True:
        if shutdown.requested():
            print("Stopped by user (Ctrl+C) - skipping transitions, compilation, and state save.")
            return
        surviving = [s for s in countdown if s["rank"] in completed_by_rank]
        if not surviving:
            break
        m = len(surviving)
        surviving_hook_active = (
            not bookends_enabled
            and shorts_hook.hook_teaser_applies(style, surviving, ranked=ranked)
        )
        surviving_hook_song = (
            shorts_hook.select_hook_song(surviving, style=style) if surviving_hook_active else None
        )
        surviving_hook_rank = int(surviving_hook_song["rank"]) if surviving_hook_song is not None else None
        surviving_first_head_trim = hook_trans_dur if surviving_hook_active else 0.0
        surviving_final_tail_trim = hook_loop_dur if surviving_hook_active else final_tail_trim
        surviving_ladder_extra = (
            shorts_hook.countdown_ladder_extra(surviving_hook_rank, style)
            if surviving_hook_active and surviving_hook_rank is not None else None
        )
        if vertical_stack:
            repair_targets = [
                (
                    song,
                    (surviving_first_head_trim, surviving_final_tail_trim) if m == 1 else (
                        surviving_first_head_trim if i == 0 else transition_duration,
                        surviving_final_tail_trim if i == m - 1 else transition_duration,
                    ),
                    (i + 1, m),
                )
                for i, song in enumerate(surviving)
            ]
        else:
            repair_targets = [
                (
                    song,
                    (
                        0.0 if i == 0 else transition_duration,
                        final_tail_trim if i == m - 1 else transition_duration,
                    ),
                    (i + 1, m),
                )
                for i, song in enumerate(surviving)
            ]
        expected_cards = {} if vertical_stack else _year_card_years(surviving)
        # A failed song leaves the ladder, so every surviving segment redraws it.
        expected_ladder = _rank_ladder(surviving)
        changed = False
        for song, expected_trims, expected_counter in repair_targets:
            rank = song["rank"]
            trims_ok = trims_by_rank[rank] == expected_trims
            expected_fades = (
                0.0 if surviving_hook_active else (edge_video_fade_in if song is surviving[0] else 0.0),
                edge_video_fade_out if song is surviving[-1] else 0.0,
            )
            fades_ok = fades_by_rank.get(rank) == expected_fades
            counter_ok = (not vertical_stack) or (counter_by_rank.get(rank) == expected_counter)
            ladder_ok = ladder_by_rank.get(rank) == (expected_ladder, surviving_ladder_extra)
            is_first = song is surviving[0]
            needs_intro = bool((bookends_enabled or vertical_stack) and is_first and rank not in intro_state_by_rank)
            expected_card = expected_cards.get(rank)
            cards_ok = card_by_rank.get(rank) == expected_card
            if trims_ok and fades_ok and counter_ok and ladder_ok and not needs_intro and cards_ok:
                continue
            head_trim, tail_trim = expected_trims
            if not cards_ok and card_by_rank.pop(rank, None):
                raw_by_rank[rank] = chorus_raw_by_rank[rank]
                song_max_duration_by_rank[rank] = effective_clip_duration
            active_raw = raw_by_rank[rank]
            song_max_dur = song_max_duration_by_rank.get(rank, effective_clip_duration)
            intro_mov = None
            intro_frames = 0
            video_fade_in, video_fade_out = expected_fades
            if vertical_stack and needs_intro:
                pre_roll_s = 0.0
                if shorts_with_intro:
                    try:
                        active_raw, pre_roll_s, song_max_dur = _prepare_shorts_lead_in(
                            song, original_raw_by_rank[rank], m, fallback_raw=raw_by_rank[rank],
                        )
                    except RuntimeError as e:
                        _log(f"  WARNING: Rank {rank} intro lead-in failed ({e}); starting on the chorus.")
                raw_by_rank[rank] = active_raw
                song_max_duration_by_rank[rank] = song_max_dur
                intro_state_by_rank[rank] = _shorts_intro_state(pre_roll_s)
            elif bookends_enabled and is_first:
                try:
                    (
                        active_raw, intro_mov, intro_frames,
                        pre_roll_s, song_max_dur, chapter_extra_s,
                    ) = _prepare_first_song_intro(
                        song, original_raw_by_rank[rank], tail_trim, fallback_raw=raw_by_rank[rank],
                    )
                    raw_by_rank[rank] = active_raw
                    song_max_duration_by_rank[rank] = song_max_dur
                    if intro_mov and intro_frames > 0:
                        intro_state_by_rank[rank] = (intro_frames, pre_roll_s, chapter_extra_s)
                    else:
                        intro_state_by_rank[rank] = (0, 0.0, 0.0)
                except RuntimeError as e:
                    _log(f"  WARNING: Rank {rank} intro repair failed ({e}); continuing without intro.")
                    intro_state_by_rank[rank] = (0, 0.0, 0.0)
            elif expected_card:
                card_by_rank[rank] = expected_card
                try:
                    active_raw, intro_mov, intro_frames, song_max_dur = _prepare_year_card(
                        song, original_raw_by_rank[rank], expected_card, head_trim,
                        fallback_raw=chorus_raw_by_rank[rank],
                    )
                    raw_by_rank[rank] = active_raw
                    song_max_duration_by_rank[rank] = song_max_dur
                except RuntimeError as e:
                    _log(f"  WARNING: Rank {rank} year card repair failed ({e}); continuing without it.")
            try:
                completed_by_rank[rank] = _encode(
                    song, active_raw, head_trim, tail_trim,
                    item_index=expected_counter[0], total_items=expected_counter[1],
                    max_duration=song_max_dur,
                    intro_mov=intro_mov, intro_frames=intro_frames,
                    video_fade_in_duration=video_fade_in,
                    video_fade_out_duration=video_fade_out,
                    with_shorts_intro=shorts_with_intro and is_first,
                    rank_ladder=expected_ladder,
                    ladder_extra=surviving_ladder_extra,
                )
                trims_by_rank[rank] = expected_trims
                fades_by_rank[rank] = expected_fades
                counter_by_rank[rank] = expected_counter
                ladder_by_rank[rank] = (expected_ladder, surviving_ladder_extra)
                _log(f"  [rank {rank}] Re-encoded boundary clip ({head_trim:.1f}s/{tail_trim:.1f}s)")
            except RuntimeError as e:
                _log(f"  ERROR: Rank {rank} ({song['title']}) - {e}\n")
                completed_by_rank.pop(rank, None)
                failed.append((rank, song["title"]))
                failure_by_rank[rank] = str(e)
                if shutdown.requested():
                    print("Stopped by user (Ctrl+C) - skipping transitions, compilation, and state save.")
                    return
                changed = True
                break
            if shutdown.requested():
                print("Stopped by user (Ctrl+C) - skipping transitions, compilation, and state save.")
                return
            changed = True
        if not changed:
            break
    if shutdown.requested():
        print("Stopped by user (Ctrl+C) - skipping transitions, compilation, and state save.")
        return
    surviving = [s for s in countdown if s["rank"] in completed_by_rank]
    surviving_hook_active = (
        not bookends_enabled
        and shorts_hook.hook_teaser_applies(style, surviving, ranked=ranked)
    )
    surviving_hook_song = (
        shorts_hook.select_hook_song(surviving, style=style) if surviving_hook_active else None
    )
    surviving_hook_rank = int(surviving_hook_song["rank"]) if surviving_hook_song is not None else None
    surviving_first_head_trim = hook_trans_dur if surviving_hook_active else 0.0
    surviving_final_tail_trim = hook_loop_dur if surviving_hook_active else final_tail_trim
    surviving_ladder_extra = (
        shorts_hook.countdown_ladder_extra(surviving_hook_rank, style)
        if surviving_hook_active and surviving_hook_rank is not None else None
    )
    enc_stage_end = time.monotonic()

    # Build the boundary transition clip between every adjacent pair of
    # surviving songs in parallel.
    transition_jobs = [
        (surviving[i]["rank"], surviving[i + 1]["rank"])
        for i in range(len(surviving) - 1)
    ]
    total_surviving = len(surviving)
    surviving_ladder = _rank_ladder(surviving)

    def _build_transition(rank_a, rank_b, item_index_a=None, item_index_b=None):
        if shutdown.requested():
            raise RuntimeError("stopped by user (Ctrl+C)")
        out_path = f"{clips_dir}/trans_rank{rank_a}_rank{rank_b}.mp4"
        t0 = time.monotonic()
        extra_trans_kwargs = (
            {
                "style": style,
                "header_title": resolved_header_title,
                "header_date": header_date,
                "item_index_a": item_index_a,
                "item_index_b": item_index_b,
                "total_items": total_surviving,
                **({"header_subtitle": resolved_header_subtitle} if resolved_header_subtitle is not None else {}),
                **(
                    {
                        "rank_ladder": surviving_ladder,
                        "ladder_ranks": (rank_a, rank_b),
                        **({"ladder_extra": surviving_ladder_extra} if surviving_ladder_extra else {}),
                    }
                    if surviving_ladder is not None else {}
                ),
            }
            if vertical_stack else {}
        )
        result = encode_transition(
            raw_by_rank[rank_a], raw_by_rank[rank_b], cw, ch, fps, out_path,
            codec=codec, video_transition=video_transition, duration=transition_duration,
            max_duration=song_max_duration_by_rank.get(rank_a, effective_clip_duration),
            use_cache=segment_cache, **extra_trans_kwargs, **narrow_kwargs,
        )
        trans_times[(rank_a, rank_b)] = time.monotonic() - t0
        return result

    transition_by_pair = {}
    trans_stage_start = trans_stage_end = time.monotonic()
    if transition_jobs:
        print(f"Building {len(transition_jobs)} transition(s)...")
        trans_stage_start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=encode_workers) as trans_pool:
            trans_futures = {
                trans_pool.submit(_build_transition, a, b, idx + 1, idx + 2): (a, b)
                for idx, (a, b) in enumerate(transition_jobs)
            }
            for future in concurrent.futures.as_completed(trans_futures):
                pair = trans_futures[future]
                try:
                    transition_by_pair[pair] = future.result()
                except RuntimeError as e:
                    _log(f"  ERROR: Transition rank {pair[0]}->{pair[1]} - {e}\n")
        trans_stage_end = time.monotonic()

    if shutdown.requested():
        print("Stopped by user (Ctrl+C) - skipping compilation and state save.")
        return

    # Raw clips are deliberately NOT cleaned up here: they live in
    # encoding.RAW_CACHE_DIR, keyed by video ID, so a song still on the
    # chart next run reuses the same file instead of re-downloading it.

    trim_mismatches = []
    for i, song in enumerate(surviving):
        rank = song["rank"]
        if len(surviving) == 1:
            expected_trims = (surviving_first_head_trim, surviving_final_tail_trim)
        else:
            expected_trims = (
                surviving_first_head_trim if i == 0 else transition_duration,
                surviving_final_tail_trim if i == len(surviving) - 1 else transition_duration,
            )
        actual_trims = trims_by_rank.get(rank)
        if actual_trims != expected_trims:
            trim_mismatches.append((rank, actual_trims, expected_trims))

    missing_transitions = [
        pair for pair in transition_jobs if not transition_by_pair.get(pair)
    ]

    if complete_lineup:
        _require_complete_lineup(
            _lineup_faults(intended_lineup, _assembled_songs(surviving), failure_by_rank)
            + [f"rank {r}: clip trims {a} differ from {e}" for r, a, e in trim_mismatches]
            + [f"rank {a} to rank {b}: transition missing" for a, b in missing_transitions]
        )

    concat_time = 0.0
    if surviving and not trim_mismatches and not missing_transitions:
        # Reassemble surviving songs in countdown order, pairing each clip with its
        # raw source, trims, and the transition into its surviving successor.
        assembly_songs = []
        for i, song in enumerate(surviving):
            rank = song["rank"]
            head_trim, tail_trim = trims_by_rank[rank]
            transition_after = None
            if i < len(surviving) - 1:
                pair = (rank, surviving[i + 1]["rank"])
                transition_after = transition_by_pair[pair]
            assembly_songs.append(SongPiece(
                video_path=completed_by_rank[rank],
                raw_clip=raw_by_rank[rank],
                head_trim=head_trim,
                tail_trim=tail_trim,
                transition_after=transition_after,
            ))

        outro_duration_rendered = 0.0
        if bookends_enabled:
            outro_mp4 = os.path.join(clips_dir, "outro.mp4")
            seg_outro_mp4 = os.path.join(clips_dir, "seg_outro.mp4")
            trans_outro_mp4 = os.path.join(clips_dir, "trans_outro.mp4")
            print("Rendering YouTube End-Screen Outro...")
            bookends_mod.render_outro_clip(
                style,
                outro_mp4,
                codec=codec,
                offline=offline,
            )
            bookends_mod.trim_outro_body_video(
                outro_mp4,
                seg_outro_mp4,
                head_trim=outro_transition_duration,
                fps=fps,
                codec=codec,
            )
            last_rank = surviving[-1]["rank"]
            encode_transition(
                raw_by_rank[last_rank],
                outro_mp4,
                cw, ch, fps,
                trans_outro_mp4,
                codec=codec,
                video_transition="fade",
                duration=outro_transition_duration,
                max_duration=song_max_duration_by_rank.get(last_rank, effective_clip_duration),
                use_cache=segment_cache,
                **narrow_kwargs,
            )
            last_piece = assembly_songs[-1]
            assembly_songs[-1] = SongPiece(
                video_path=last_piece.video_path,
                raw_clip=last_piece.raw_clip,
                head_trim=last_piece.head_trim,
                tail_trim=last_piece.tail_trim,
                transition_after=trans_outro_mp4,
            )
            # The outro audio is normalized when the outro is built.
            assembly_songs.append(SongPiece(
                video_path=seg_outro_mp4,
                raw_clip=outro_mp4,
                head_trim=outro_transition_duration,
                tail_trim=0.0,
                transition_after=None,
                level_audio=False,
            ))
            outro_duration_rendered = float(bookends_cfg["outro_duration"])

        hook_duration_s = 0.0
        has_shorts_hook = False
        if surviving_hook_active and surviving_hook_song is not None:
            h_rank = surviving_hook_song["rank"]
            h_raw = hook_raw_by_rank.get(h_rank) or original_raw_by_rank.get(h_rank) or raw_by_rank[h_rank]
            first_song_rank = surviving[0]["rank"]
            hook_mp4 = os.path.join(clips_dir, "seg_shorts_hook.mp4")
            print("Rendering Shorts #2 upset opening hook...")
            _, hook_frames = shorts_hook.encode_shorts_hook(
                style,
                surviving_hook_song,
                h_raw,
                out_path=hook_mp4,
                codec=codec,
                header_title=resolved_header_title,
                header_date=header_date,
                header_subtitle=resolved_header_subtitle,
                total_items=total_surviving,
                rank_ladder=surviving_ladder,
                use_cache=segment_cache,
            )
            trans_hook_mp4 = None
            if hook_trans_dur > 0.0:
                trans_hook_mp4 = os.path.join(clips_dir, "trans_shorts_hook.mp4")
                if shorts_hook.uses_hero_crop(style):
                    shorts_hook.encode_hook_transition(
                        style,
                        h_raw,
                        raw_by_rank[first_song_rank],
                        out_path=trans_hook_mp4,
                        codec=codec,
                        video_transition=video_transition,
                        duration=hook_trans_dur,
                        hook_total_dur=hook_total_dur,
                        header_title=resolved_header_title,
                        header_date=header_date,
                        header_subtitle=resolved_header_subtitle,
                        total_items=total_surviving,
                        rank_ladder=surviving_ladder,
                        next_rank=first_song_rank,
                        countdown_ladder_extra_kw=surviving_ladder_extra,
                        use_cache=segment_cache,
                    )
                else:
                    extra_hook_trans_kw = {
                        "style": style,
                        "header_title": resolved_header_title,
                        "header_date": header_date,
                        "item_index_a": 1,
                        "item_index_b": 1,
                        "total_items": total_surviving,
                        **({"header_subtitle": resolved_header_subtitle} if resolved_header_subtitle is not None else {}),
                        **(
                            {
                                "rank_ladder": surviving_ladder,
                                "ladder_ranks": (h_rank, first_song_rank),
                                "ladder_extra": (
                                    shorts_hook.hook_ladder_extra(style),
                                    surviving_ladder_extra,
                                ),
                            }
                            if surviving_ladder is not None else {}
                        ),
                    }
                    encode_transition(
                        h_raw,
                        raw_by_rank[first_song_rank],
                        cw, ch, fps,
                        trans_hook_mp4,
                        codec=codec,
                        video_transition=video_transition,
                        duration=hook_trans_dur,
                        max_duration=hook_total_dur,
                        use_cache=segment_cache,
                        **extra_hook_trans_kw,
                        **narrow_kwargs,
                    )
            assembly_songs.insert(0, SongPiece(
                video_path=hook_mp4,
                raw_clip=h_raw,
                head_trim=0.0,
                tail_trim=hook_trans_dur,
                transition_after=trans_hook_mp4,
            ))
            if surviving_final_tail_trim > 0.0 and len(assembly_songs) > 1:
                last_song_rank = surviving[-1]["rank"]
                trans_loop_mp4 = os.path.join(clips_dir, "trans_shorts_loop.mp4")
                shorts_hook.encode_loop_transition(
                    style,
                    raw_by_rank[last_song_rank],
                    hook_mp4,
                    out_path=trans_loop_mp4,
                    codec=codec,
                    video_transition=video_transition,
                    duration=surviving_final_tail_trim,
                    last_max_dur=song_max_duration_by_rank.get(last_song_rank, effective_clip_duration),
                    header_title=resolved_header_title,
                    header_date=header_date,
                    header_subtitle=resolved_header_subtitle,
                    total_items=total_surviving,
                    rank_ladder=surviving_ladder,
                    last_rank=last_song_rank,
                    countdown_ladder_extra_kw=surviving_ladder_extra,
                    use_cache=segment_cache,
                )
                last_piece = assembly_songs[-1]
                assembly_songs[-1] = SongPiece(
                    video_path=last_piece.video_path,
                    raw_clip=last_piece.raw_clip,
                    head_trim=last_piece.head_trim,
                    tail_trim=last_piece.tail_trim,
                    transition_after=last_piece.transition_after,
                    level_audio=last_piece.level_audio,
                    loop_transition=trans_loop_mp4,
                )
            hook_duration_s = (hook_frames / float(fps)) + hook_trans_dur
            has_shorts_hook = True

        if shutdown.requested():
            print("Stopped by user (Ctrl+C) - skipping compilation and state save.")
            return

        first_rank = surviving[0]["rank"]
        _, intro_overlay_s, chapter_extra_s = intro_state_by_rank.get(first_rank, (0, 0.0, 0.0))
        effective_intro_s = hook_duration_s if has_shorts_hook else float(chapter_extra_s)
        meta_payload = {
            "bookends_enabled": bookends_enabled,
            "intro_duration": round(effective_intro_s, 4),
            "intro_overlay_duration": round(float(intro_overlay_s), 4),
            "outro_duration": round(float(outro_duration_rendered), 4),
            "first_song_rank": first_rank,
        }
        concat_kwargs = {}
        try:
            frame_counts = encoding.assembly_frame_counts(assembly_songs)
        except RuntimeError as err:
            print(f"WARNING - Could not measure song start times: {err}")
        else:
            concat_kwargs["frame_counts"] = frame_counts
            song_starts = encoding.song_start_times(*frame_counts, fps)
            song_starts_for_ranks = song_starts[1:] if has_shorts_hook else song_starts
            meta_payload["song_starts"] = render_meta.song_starts_field(
                [s["rank"] for s in surviving], song_starts_for_ranks,
            )

        t0 = time.monotonic()
        compilation_path = f"{clips_dir}/final_compilation.mp4"
        concat_kwargs["metadata"] = render_meta.container_tags(meta_payload)
        if edge_audio_fade_in > 0.0:
            concat_kwargs["fade_in_duration"] = edge_audio_fade_in
        if edge_audio_fade_out > 0.0:
            concat_kwargs["fade_out_duration"] = edge_audio_fade_out
        try:
            concatenate_clips(
                assembly_songs,
                output_path=compilation_path,
                codec=codec,
                cw=cw, ch=ch, fps=fps,
                **concat_kwargs,
            )
        except RuntimeError:
            if shutdown.requested():
                try:
                    os.remove(compilation_path)
                except OSError:
                    pass
                print("Stopped by user (Ctrl+C) - skipping compilation and state save.")
                return
            raise
        if shutdown.requested():
            try:
                os.remove(compilation_path)
            except OSError:
                pass
            print("Stopped by user (Ctrl+C) - skipping compilation and state save.")
            return
        concat_time = time.monotonic() - t0
        print(f"Compilation saved -> {compilation_path}\n")

        meta_path = Path(clips_dir) / render_meta.SIDECAR_NAME
        if bookends_enabled or vertical_stack or meta_path.is_file():
            try:
                render_meta.write_sidecar(clips_dir, meta_payload)
            except OSError as err:
                print(f"WARNING - Could not write render metadata: {err}")

        thumbnail_hero = None
        if not vertical_stack:
            thumbnail_path = os.path.join(clips_dir, "thumbnail.jpg")
            try:
                if os.path.exists(thumbnail_path):
                    os.remove(thumbnail_path)
            except OSError:
                pass
            try:
                from render.thumbnail import DEFAULT_FONT_PATH, generate_chart_thumbnail, resolve_hero
                from shared.youtube_api import extract_video_id

                clip_paths_by_id = {}
                for song in surviving:
                    raw_path = original_raw_by_rank.get(song["rank"]) or raw_by_rank.get(song["rank"])
                    if not raw_path:
                        continue
                    url = song.get("url") or ""
                    vid = extract_video_id(url) if url else ""
                    if vid:
                        clip_paths_by_id[vid] = raw_path
                    if url:
                        clip_paths_by_id[url] = raw_path
                # The stored hero is this episode's own on a same-day re-render, else the prior episode's.
                dynamic_hero = bool(definition) and definition.get("thumbnail_hero") == "dynamic"
                episode = (resolved_target_date or date.today()).isoformat()
                stored = load_thumbnail_hero(csv_path) if dynamic_hero and not debut else None
                stored_id = (extract_video_id(stored[0]) or "") if stored else ""
                same_episode = bool(stored) and stored[1] == episode
                hero = resolve_hero(
                    surviving,
                    dynamic=True,
                    prior_hero="" if same_episode else stored_id,
                    current_hero=stored_id if same_episode else "",
                    clip_paths=clip_paths_by_id,
                    allow_remote=not offline,
                    chart_name=chart_name,
                ) if dynamic_hero else None
                generate_chart_thumbnail(
                    surviving,
                    thumbnail_path,
                    chart_name=chart_name or run_slug,
                    hero_image=hero.image if hero else None,
                    clip_paths=clip_paths_by_id,
                    allow_remote=not offline,
                    reference_date=resolved_target_date,
                    allow_incomplete_date=allow_incomplete_date,
                    font_path=style.get("font_bold") or DEFAULT_FONT_PATH,
                )
                print(f"Thumbnail saved -> {thumbnail_path}\n")
                if hero:
                    thumbnail_hero = (hero.song["url"], episode)
            except Exception as exc:
                try:
                    if os.path.exists(thumbnail_path):
                        os.remove(thumbnail_path)
                except OSError:
                    pass
                print(f"WARNING - Thumbnail generation failed: {exc}\n")

        save_run_state(songs, csv_path, views_delta_days=views_delta_days, ranked=ranked,
                       track_title_cleanup=bool(chart_name or search), debut=debut, thumbnail_hero=thumbnail_hero)
        _pending_titles_cache_path(csv_path).unlink(missing_ok=True)
        print(f"Updated {csv_path} for next run.\n")

        if not shutdown.requested() and os.path.isfile(compilation_path) and os.path.getsize(compilation_path) > 0:
            used_ids = []
            for song in surviving:
                vis_id = encoding.video_id_for_clip(original_raw_by_rank.get(song["rank"]) or song.get("url") or "")
                if vis_id:
                    used_ids.append(vis_id)
                aud_url = (song.get("audio_url") or "").strip()
                if aud_url:
                    aud_id = encoding.video_id_for_clip(aud_url)
                    if aud_id:
                        used_ids.append(aud_id)
            try:
                encoding.record_clip_usage(used_ids)
            except OSError as e:
                print(f"WARNING - Could not update clip usage tracking: {e}")
            removed_count, removed_bytes = _cleanup_render_intermediates(clips_dir, assembly_songs)
            if removed_count:
                print(
                    f"Cleaned {removed_count} intermediate clip(s) "
                    f"({removed_bytes / (1024 * 1024):.1f} MB) in {clips_dir}.\n"
                )
    elif surviving:
        reasons = []
        if trim_mismatches:
            details = ", ".join(f"rank {r} ({a} != {e})" for r, a, e in trim_mismatches)
            reasons.append(f"mismatched trims: {details}")
        if missing_transitions:
            details = ", ".join(f"{a}->{b}" for a, b in missing_transitions)
            reasons.append(f"missing transitions: {details}")
        _log(f"  ERROR: Assembly check failed ({'; '.join(reasons)}) - skipping compilation and state save.\n")

    total_time = time.monotonic() - t_pipeline_start
    dl_span    = dl_stage_end - dl_stage_start
    enc_span   = enc_stage_end - enc_stage_start if enc_stage_start else 0.0
    trans_span = trans_stage_end - trans_stage_start

    print("=" * 55)
    print("Run summary")
    print("=" * 55)
    print(f"Total time:       {_fmt_secs(total_time)}")
    print(f"Download stage:   {_fmt_secs(dl_span)}  ({dl_span / total_time:.0%} of total)"
          f"  [{len(dl_times)}/{n} songs, {download_workers} workers, avg {_avg(dl_times.values()):.1f}s/song]")
    print(f"Encode stage:     {_fmt_secs(enc_span)}  ({enc_span / total_time:.0%} of total)"
          f"  [{len(enc_times)}/{n} songs, {encode_workers} workers, avg {_avg(enc_times.values()):.1f}s/song]")
    if transition_jobs:
        print(f"Transition stage: {_fmt_secs(trans_span)}  ({trans_span / total_time:.0%} of total)"
              f"  [{len(trans_times)}/{len(transition_jobs)} built, avg {_avg(trans_times.values()):.1f}s each]")
    print(f"Final concat:     {_fmt_secs(concat_time)}  ({concat_time / total_time:.0%} of total)")
    print("(Download/encode stages overlap by design - percentages won't sum to 100%.)")
    print("=" * 55)

    if failed:
        print("\nFailed songs:")
        for rank, title in failed:
            print(f"  Rank {rank}: {title} ({failure_by_rank.get(rank, 'failed')})")
