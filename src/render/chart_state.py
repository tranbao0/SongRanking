"""
Chart state: reading and writing songs.csv, merging prior-run history
(views/rank deltas), and assigning rank-change badges. Holds the CSV
schema and ranking rules separately from download/encode orchestration.
"""

import csv
import os
from datetime import date, datetime

from shared import config, mv_filter

DATA_FILE = str(config.SONGS_CSV)
FIELDNAMES = [
    "rank", "title", "artist", "url", "peak", "months_on_chart",
    "is_new_entry", "start", "end", "years_on_chart", "release_date",
    "last_views", "last_rank",
    "views_baseline", "views_baseline_at",
]

_HISTORY_KEYS = (
    "url", "last_views", "last_rank", "peak", "months_on_chart", "start", "end",
    "views_baseline", "views_baseline_at", "title_cleaned", "audio_url",
    "view_sources",
)


def format_view_sources(raw) -> str:
    """Serialize View Sources as a compact CSV cell such as 'MV:52,AUDIO:48,LIVE:<1'."""
    return ",".join(f"{bucket}:{pct}" for bucket, pct in mv_filter.parse_view_sources(raw))


def _state_key(row: dict) -> str:
    """Chart identity of a row: the act on act charts, the video url otherwise."""
    return row.get("act") or row["url"]


# Prior-episode comparison fields. A debut episode clears them so movement,
# view gains, badges, peaks, and chart months start from this episode.
BASELINE_KEYS = ("last_views", "last_rank", "peak", "months_on_chart", "views_baseline", "views_baseline_at")


def without_baseline(row: dict) -> dict:
    """Return a copy of a chart row with its prior-episode comparison fields cleared."""
    return {**row, **{key: "" for key in BASELINE_KEYS}}


def months_on_chart(song: dict) -> int:
    """
    This episode's MONTHS ON CHARTS for a charted song: its stored count from
    the previous episode plus one. A song new to the chart starts at 1. A
    previous CSV row with views but no count has at least that one episode.
    """
    stored = str(song.get("months_on_chart") or "").strip()
    if stored.isdigit():
        return int(stored) + 1
    return 2 if str(song.get("last_views") or "").strip() else 1


def load_history(csv_path, *, debut: bool = False):
    """
    Return a dict keyed by URL (by act on act charts) containing url,
    last_views, last_rank, peak, months on chart, start, end, views
    baseline, and title cleanup status from the previous run's CSV.

    A chart without a saved CSV has no history. With `debut`, the saved CSV
    is a draft: its clip windows and cleaned titles carry over, and its
    comparison fields are cleared.
    """
    if not os.path.exists(csv_path):
        return {}
    history = {
        _state_key(row): {k: row.get(k, "") for k in _HISTORY_KEYS}
        for row in load_songs(csv_path)
    }
    if debut:
        history = {key: without_baseline(row) for key, row in history.items()}
    return history


def _baseline_is_active(baseline_at: str, views_delta_days: int | None, today: date) -> bool:
    """True when a stored baseline is still inside its retention window."""
    if not views_delta_days or not baseline_at:
        return False
    try:
        started = date.fromisoformat(baseline_at.strip())
    except ValueError:
        return False
    return (today - started).days < views_delta_days


def compute_views_gained(current_views: int, song: dict, views_delta_days: int | None = None,
                         today: date | None = None) -> int | None:
    """
    Views gained for the overlay delta.

    When views_delta_days is set and the song still has an active
    views_baseline, gained is current - baseline (accumulates across runs
    in the same period). Otherwise gained is current - last_views (the
    every-run default, also used when a retained baseline has expired).
    """
    today = today or date.today()
    baseline_raw = (song.get("views_baseline") or "").strip()
    baseline_at  = (song.get("views_baseline_at") or "").strip()

    if baseline_raw and _baseline_is_active(baseline_at, views_delta_days, today):
        return current_views - int(baseline_raw)

    raw_last = (song.get("last_views") or "").strip()
    if raw_last:
        return current_views - int(raw_last)
    return None


def songs_from_search(results, history):
    """
    Convert search_kpop() results into pipeline song dicts, merging in
    history (last_views, last_rank, peak, clip timestamps, views baseline)
    by URL, or by act on act charts. Clip timestamps, audio, and view
    sources carry over only while the act's featured video stays the same.
    Pre-populates _meta so pre_fetch_all skips redundant yt-dlp calls.
    """
    songs = []
    for r in results:
        hist = history.get(_state_key(r), {})
        video_hist = hist if hist.get("url", r["url"]) == r["url"] else {}
        song = {
            "title":          r["title"],
            "artist":         r["uploader"],
            "url":            r["url"],
            "rank":           "",
            "peak":           hist.get("peak", ""),
            "months_on_chart": hist.get("months_on_chart", ""),
            "is_new_entry":   "false",
            "start":          video_hist.get("start") or "00:01:00",
            "end":            video_hist.get("end")   or "00:01:15",
            "years_on_chart": str(r["years_on_chart"]),
            "release_date":   r["release_date"],
            "last_views":     hist.get("last_views", ""),
            "last_rank":      hist.get("last_rank",  ""),
            "views_baseline":    hist.get("views_baseline", ""),
            "views_baseline_at": hist.get("views_baseline_at", ""),
            "_raw_title":     r["title"],
            "_meta": {
                "views":           r["views"],
                "release_year":    r["release_year"],
                "release_date":    r["release_date"],
                "years_on_chart":  r["years_on_chart"],
            },
        }
        audio_url = (r.get("audio_url") or video_hist.get("audio_url") or "").strip()
        if audio_url:
            song["audio_url"] = audio_url
        if r.get("credit_act"):
            song["_credit_act"] = r["credit_act"]
            song["_credit_aliases"] = tuple(r.get("credit_aliases") or ())
        view_sources = format_view_sources(r.get("view_sources") or video_hist.get("view_sources"))
        if view_sources:
            song["view_sources"] = view_sources
        if r.get("act"):
            song["act"] = r["act"]
            song["releases"] = str(r["releases"])
            song["debut_year"] = str(r.get("debut_year") or "")
        if r.get("chart_year"):
            song["chart_year"] = str(r["chart_year"])
            song["year_rank"] = str(r["year_rank"])
        songs.append(song)
    return songs


def pre_fetch_all(songs, batch_fetch_metadata, views_delta_days: int | None = None,
                  preserve_order: bool = False, ranked: bool = True):
    """
    Fetch view count + release metadata for every song upfront (skipped when
    search/chart pre-populates _meta). Sorts by descending view count unless
    preserve_order is True (used for chart runs, where compute_chart already
    decided the order), assigns 1-based positions, and computes views gained
    and rank movement when ranked is True.
    """
    print("Fetching metadata for all songs...\n")

    need_fetch = [song["url"] for song in songs if "_meta" not in song]
    fetched    = batch_fetch_metadata(need_fetch) if need_fetch else {}
    today      = date.today()

    enriched = []
    for song in songs:
        print(f"  {song['title']} by {song['artist']}...")

        if "_meta" in song:
            meta = song["_meta"]
            print(f"    Views: {meta['views']:,}  |  Year: {meta['release_year']}  (from search)")
        else:
            meta = fetched.get(song["url"])
            if meta is None:
                print("    WARNING: metadata fetch failed, skipping.")
                continue
            print(f"    Views: {meta['views']:,}  |  Year: {meta['release_year']}")

        views_gained = compute_views_gained(
            meta["views"], song, views_delta_days=views_delta_days, today=today,
        ) if ranked else None

        if views_gained is not None:
            print(f"    +{views_gained:,} views gained")

        enriched.append({**song, "_meta": meta, "_views_gained": views_gained, "_entry_type": ""})

    if not preserve_order:
        enriched.sort(key=lambda s: s["_meta"]["views"], reverse=True)

    for i, song in enumerate(enriched):
        new_rank     = i + 1
        song["rank"] = str(new_rank)

        if not ranked:
            song["_rank_change"] = ""
            song["peak"] = ""
            continue

        raw_last_rank = song.get("last_rank", "").strip()
        if raw_last_rank:
            last_rank = int(raw_last_rank)
            if new_rank < last_rank:
                song["_rank_change"] = f"↑{last_rank - new_rank}"
            elif new_rank > last_rank:
                song["_rank_change"] = f"↓{new_rank - last_rank}"
            else:
                song["_rank_change"] = "\u2014"
        else:
            song["_rank_change"] = ""

    print()
    return enriched


def determine_badges(songs, history=None):
    """
    Assign _entry_type and finalise peak and _months_on_chart for each song.

    Badge priority (highest wins):
      highest_jump     - biggest positive rank improvement (needs last_rank)
      highest_increase - biggest views_gained (needs last_views); excludes best_jump
      re_entry         - has last_views but no last_rank (dropped off, now back)
      new_entry        - no last_views on an established chart within its prior rank range
      ""               - continuously charted, debut run, or expanded-range slot
    """
    # Finalise peak: best (lowest-numbered) rank seen across all runs
    for song in songs:
        new_rank      = int(song["rank"])
        hist_peak_str = song.get("peak", "").strip()
        if hist_peak_str:
            song["peak"] = str(min(new_rank, int(hist_peak_str)))
        else:
            song["peak"] = song["rank"]
        song["_months_on_chart"] = months_on_chart(song)

    prior_rows = list(history.values()) if history is not None else songs
    prior_ranks = [
        int(raw)
        for row in prior_rows
        if (raw := str(row.get("last_rank") or "").strip()).isdigit()
    ]
    has_prior_chart = any(
        str(row.get("last_views") or "").strip() or str(row.get("last_rank") or "").strip()
        for row in prior_rows
    )
    prev_max_rank = max(prior_ranks) if prior_ranks else 0

    def rank_jump(s):
        raw = s.get("last_rank", "").strip()
        return int(raw) - int(s["rank"]) if raw else -1  # positive = climbed

    jumped    = [s for s in songs if rank_jump(s) > 0]
    best_jump = max(jumped, key=rank_jump, default=None)

    gainers = [
        s for s in songs
        if s["_views_gained"] is not None and s["_views_gained"] > 0
        and s is not best_jump
    ]
    best_increase = max(gainers, key=lambda s: s["_views_gained"], default=None)

    for song in songs:
        last_views = song.get("last_views", "").strip()
        last_rank  = song.get("last_rank",  "").strip()
        new_rank   = int(song["rank"])

        if song is best_jump:
            song["_entry_type"] = "highest_jump"
        elif song is best_increase:
            song["_entry_type"] = "highest_increase"
        elif last_views and not last_rank:
            song["_entry_type"] = "re_entry"
        elif not last_views:
            # Suppress new_entry on debut charts and expanded tail ranks.
            if not has_prior_chart or (prev_max_rank > 0 and new_rank > prev_max_rank):
                song["_entry_type"] = ""
            else:
                song["_entry_type"] = "new_entry"
        else:
            song["_entry_type"] = ""

    return songs


def _update_views_baseline(row: dict, song: dict, current_views: int,
                           views_delta_days: int | None, today: date) -> None:
    """
    Keep or refresh the retained views baseline used for overlay deltas.

    last_views is always the latest measured count (see save_run_state).
    views_baseline stays fixed for views_delta_days after it is set so
    gained can accumulate across runs in that window. When the window
    expires (or no baseline exists yet), a new period starts.

    First-time migration from a pre-retention CSV: seed the baseline from
    the song's prior last_views (the value this run already used for
    gained) so the period continues from that measurement instead of
    resetting to current and wiping the delta.
    """
    today_str = today.isoformat()
    if not views_delta_days:
        # Every-run mode: baseline columns stay empty / unused.
        row["views_baseline"] = row.get("views_baseline", "") or ""
        row["views_baseline_at"] = row.get("views_baseline_at", "") or ""
        return

    baseline = (row.get("views_baseline") or "").strip()
    baseline_at = (row.get("views_baseline_at") or "").strip()
    if baseline and _baseline_is_active(baseline_at, views_delta_days, today):
        return

    prior_last = (song.get("last_views") or "").strip()
    if not baseline and prior_last:
        row["views_baseline"] = prior_last
        row["views_baseline_at"] = today_str
        return

    row["views_baseline"] = str(current_views)
    row["views_baseline_at"] = today_str


def load_thumbnail_hero(csv_path):
    """
    Return `(url, episode date)` of the song the saved CSV records as its
    thumbnail hero, or None when it records none.
    """
    if not os.path.exists(csv_path):
        return None
    for row in load_songs(csv_path):
        episode = (row.get("thumbnail_hero") or "").strip()
        if episode:
            return row.get("url", ""), episode
    return None


def save_run_state(songs, csv_path, views_delta_days: int | None = None,
                   today: date | None = None, ranked: bool = True,
                   *, track_title_cleanup: bool = True, debut: bool = False,
                   thumbnail_hero: tuple[str, str] | None = None):
    """
    Persist current chart state to CSV:
    - Current chart songs: update rank (list position), last_views, clip
      start/end when supplied, and when ranked is True also last_rank and peak
      (left blank when ranked is False).
    - When views_delta_days is set, also retain views_baseline until that
      many days have passed since views_baseline_at (see
      _update_views_baseline).
    - Ranked charts save each song's months on chart (see months_on_chart).
    - Songs that fell off the chart: keep last_views and months_on_chart, clear
      rank and last_rank so they are excluded from active chart order and
      detected as re-entries that continue their count if they return.
    - Songs new to the CSV are added as fresh rows.
    - Chart CSVs record whether title cleanup completed for each song.
    - Act charts key rows by act and record its act, releases, and debut year.
    - Multi-year charts record each song's chart year and rank in that year.
    - With `debut`, the saved CSV is a draft: its comparison fields and its
      off-chart rows are dropped, so the next episode compares against this one.
    - `thumbnail_hero` is `(url, episode date)` of this episode's thumbnail
      hero. The hero row stores the date in thumbnail_hero and every other row
      stores a blank. Without it, the stored hero stays.
    """
    today = today or date.today()
    current_keys = {_state_key(s) for s in songs}
    views_map    = {_state_key(s): s["_meta"]["views"] for s in songs}
    rank_map     = {_state_key(s): s["rank"] for s in songs}
    peak_map     = {_state_key(s): s.get("peak", s["rank"]) for s in songs}

    existing_rows = {}
    fieldnames    = list(FIELDNAMES)
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows   = list(reader)
            fieldnames = list(reader.fieldnames or fieldnames)
        for row in rows:
            row.setdefault("title_cleaned", "true")
            existing_rows[_state_key(row)] = without_baseline(row) if debut else row

    for col in ("start", "end", "last_views", "last_rank", "release_date",
                "views_baseline", "views_baseline_at", "months_on_chart"):
        if col not in fieldnames:
            fieldnames.append(col)
    if track_title_cleanup and "title_cleaned" not in fieldnames:
        fieldnames.append("title_cleaned")
    has_audio_urls = any((song.get("audio_url") or "").strip() for song in songs)
    if has_audio_urls and "audio_url" not in fieldnames:
        fieldnames.append("audio_url")
    has_view_sources = any(format_view_sources(song.get("view_sources")) for song in songs)
    if has_view_sources and "view_sources" not in fieldnames:
        fieldnames.append("view_sources")
    if any(song.get("act") for song in songs):
        fieldnames.extend(col for col in ("act", "releases", "debut_year") if col not in fieldnames)
    if any(song.get("chart_year") for song in songs):
        fieldnames.extend(col for col in ("chart_year", "year_rank") if col not in fieldnames)

    chart_rows = []
    for song in songs:
        url = song["url"]
        key = _state_key(song)
        start = song.get("start").strip() if isinstance(song.get("start"), str) else ""
        end   = song.get("end").strip()   if isinstance(song.get("end"), str)   else ""
        row = existing_rows.get(key) or {
            "rank":          song["rank"],
            "title":         song["title"],
            "artist":        song["artist"],
            "url":           url,
            "peak":          song.get("peak", song["rank"]) if ranked else "",
            "is_new_entry":  "false",
            "start":         start or "00:01:00",
            "end":           end   or "00:01:15",
            "years_on_chart": str(song["_meta"]["years_on_chart"]),
            "release_date":  song["_meta"]["release_date"],
            "last_views":    "",
            "last_rank":     "",
            "views_baseline": "",
            "views_baseline_at": "",
        }
        current_views = views_map[key]
        row["rank"]         = str(rank_map[key])
        row["title"]        = song["title"]
        row["artist"]       = song["artist"]
        row["url"]          = url
        if song.get("act"):
            row["act"]      = song["act"]
            row["releases"] = song["releases"]
            row["debut_year"] = song["debut_year"]
        if song.get("chart_year"):
            row["chart_year"] = song["chart_year"]
            row["year_rank"] = song["year_rank"]
        row["title_cleaned"] = song.get("title_cleaned", "false")
        if "audio_url" in fieldnames:
            row["audio_url"] = (song.get("audio_url") or "").strip()
        if "view_sources" in fieldnames:
            row["view_sources"] = format_view_sources(song.get("view_sources"))
        if start and end:
            row["start"]    = start
            row["end"]      = end
        row["last_views"]   = str(current_views)
        row["last_rank"]    = str(rank_map[key]) if ranked else ""
        row["peak"]         = str(peak_map[key]) if ranked else ""
        row["months_on_chart"] = str(song.get("_months_on_chart") or months_on_chart(song)) if ranked else ""
        row["release_date"] = song["_meta"]["release_date"]
        _update_views_baseline(row, song, current_views, views_delta_days, today)
        chart_rows.append(row)

    chart_rows.sort(key=lambda r: int(r.get("rank") or 999))

    # Songs from previous runs no longer on chart: keep last_views, clear rank and last_rank
    offchart_rows = []
    for key, row in existing_rows.items():
        if key not in current_keys and not debut:
            row["rank"] = ""
            row["last_rank"] = ""
            offchart_rows.append(row)

    if thumbnail_hero is not None:
        if "thumbnail_hero" not in fieldnames:
            fieldnames.append("thumbnail_hero")
        hero_url, episode = thumbnail_hero
        for row in chart_rows + offchart_rows:
            row["thumbnail_hero"] = episode if row.get("url") == hero_url else ""

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(chart_rows + offchart_rows)


def load_songs(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row.setdefault("title_cleaned", "true")
        if row.get("act"):
            row.setdefault("debut_year", "")
    return rows


def songs_from_csv(csv_path):
    """
    Load a CSV and use its own stored columns (last_views, release_date,
    years_on_chart) as this run's metadata, instead of fetching anything
    live - a fully offline rebuild of whatever the last successful run
    already computed. Used both for `csv` mode's --offline flag and as
    `chart` mode's automatic fallback when compute_chart can't reach the
    registry/YouTube (see run_pipeline). Reusing last_views as this run's
    view count means views_gained comes out 0 - nothing fresher is
    available - rather than pretending a number the broken source can't
    currently supply.
    """
    songs = load_songs(csv_path)
    for row in songs:
        release_str = row.get("release_date", "").strip()
        release = datetime.strptime(release_str, "%Y.%m.%d").date() if release_str else None
        row["_meta"] = {
            "views":           int(row.get("last_views") or 0),
            "release_year":    release.year if release else None,
            "release_date":    release_str,
            "years_on_chart":  int(row.get("years_on_chart") or 1),
        }
    return songs


def clean_csv_titles(csv_path):
    """
    Re-run AI title cleanup against every existing row in the CSV and
    overwrite title/artist in place. --search only cleans rows freshly
    returned by that search (rows merged in from a prior CSV are left
    as-is), so this is the way to retroactively clean everything already
    on the chart without deleting and re-searching.
    """
    from shared.title_cleaner import clean_titles

    if not os.path.exists(csv_path):
        print(f"{csv_path} does not exist - nothing to clean.")
        return

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    print(f"Cleaning titles for {len(rows)} song(s) via AI...")
    clean_titles(rows)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Updated {csv_path} with cleaned titles.")
