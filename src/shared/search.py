"""
Search for K-pop songs via yt-dlp and print ranked results.

Usage:
  python src/shared/search.py "kpop songs" --limit 20
  python src/shared/search.py "kpop hits" --csv          # emit CSV rows ready for songs.csv
  python src/shared/search.py "kpop hits" --no-filter    # skip duration/title filtering

yt-dlp does the heavy lifting: ytsearch<N> + --flat-playlist + --print
fetches metadata without downloading any video.
"""

import sys
import argparse
import subprocess
from datetime import date

from shared.dates import months_since
from shared.mv_filter import is_valid_mv
from shared.ytdlp_throttle import run_ytdlp


PRINT_TEMPLATE = (
    "%(id)s|||%(title)s|||%(uploader)s"
    "|||%(view_count)s|||%(upload_date)s|||%(duration)s"
)


def search_kpop(query: str, limit: int = 50, filter_mv: bool = True) -> list[dict]:
    """
    Run yt-dlp search and return a list of result dicts.
    Fields: id, title, uploader, views, upload_date, duration, url, release_date,
    years_on_chart, months_on_chart

    When filter_mv=True (default), removes compilations, playlists, and
    videos outside the typical MV duration range before returning.
    Results are sorted by view count descending.
    """
    # Fetch more than needed to compensate for filtered-out results.
    fetch_n = min(limit * 3, 200) if filter_mv else limit

    try:
        result = run_ytdlp(
            "--flat-playlist", "--print", PRINT_TEMPLATE, f"ytsearch{fetch_n}:{query}",
        )
    except subprocess.CalledProcessError as error:
        reason = (error.stderr or "").strip() or error
        print(f"[yt-dlp] Search failed: {reason}", file=sys.stderr)
        return []
    except OSError as error:
        print(f"[yt-dlp] Search failed: {error}", file=sys.stderr)
        return []

    songs = []
    for line in result.stdout.strip().splitlines():
        parts = line.split("|||")
        if len(parts) != 6:
            continue

        vid_id, title, uploader, view_count_raw, upload_date_raw, duration_raw = parts

        try:
            views = int(view_count_raw)
        except ValueError:
            views = 0

        try:
            duration = int(float(duration_raw))
        except (ValueError, TypeError):
            duration = 0

        if len(upload_date_raw) == 8:
            release_date = date(int(upload_date_raw[:4]), int(upload_date_raw[4:6]), int(upload_date_raw[6:8]))
        else:
            release_date = date.today()
        release_year = release_date.year

        years_on_chart = max(1, date.today().year - release_year + 1)
        months_on_chart = months_since(release_date)

        songs.append({
            "id":              vid_id.strip(),
            "title":           title.strip(),
            "uploader":        uploader.strip(),
            "views":           views,
            "upload_date":     upload_date_raw.strip(),
            "duration":        duration,
            "release_year":    release_year,
            "release_date":    release_date.strftime("%Y.%m.%d"),
            "years_on_chart":  years_on_chart,
            "months_on_chart": months_on_chart,
            "url":             f"https://www.youtube.com/watch?v={vid_id.strip()}",
        })

    if filter_mv:
        before = len(songs)
        songs  = [s for s in songs if is_valid_mv(s["title"], s.get("duration") or 0)]
        removed = before - len(songs)
        if removed:
            print(f"  Filtered out {removed} non-MV result(s) "
                  f"(compilations / wrong duration).", file=sys.stderr)

    songs.sort(key=lambda s: s["views"], reverse=True)
    return songs[:limit]


def print_table(songs: list[dict]) -> None:
    """Print results as a formatted table."""
    if not songs:
        print("No results found.")
        return

    header = f"{'#':<4} {'Views':>14}  {'Dur':>5}  {'Title':<45}  {'Uploader':<30}  {'Year'}"
    print(header)
    print("-" * len(header))
    for i, s in enumerate(songs, 1):
        title    = s["title"][:43] + ".." if len(s["title"]) > 45 else s["title"]
        uploader = s["uploader"][:28] + ".." if len(s["uploader"]) > 30 else s["uploader"]
        dur_min  = f"{s['duration'] // 60}:{s['duration'] % 60:02d}" if s["duration"] else "--:--"
        print(f"{i:<4} {s['views']:>14,}  {dur_min:>5}  {title:<45}  {uploader:<30}  {s['release_year']}")


def print_csv(songs: list[dict]) -> None:
    """
    Emit CSV rows compatible with data/songs.csv so they can be piped in directly.
    Ranks are assigned by view count (most views = rank 1).
    """
    print("rank,title,artist,url,peak,is_new_entry,start,end,years_on_chart,last_views,last_rank")
    for i, s in enumerate(songs, 1):
        title  = s["title"].replace(",", " ")
        artist = s["uploader"].replace(",", " ")
        print(
            f"{i},{title},{artist},{s['url']},{i},false,"
            f"00:01:00,00:01:15,{s['years_on_chart']},,"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Search YouTube for K-pop songs via yt-dlp.")
    parser.add_argument("query", help='Search query, e.g. "kpop songs 2024"')
    parser.add_argument("--limit", type=int, default=50,
                        help="Max results to return after filtering (default: 50)")
    parser.add_argument("--csv", action="store_true",
                        help="Output CSV rows for songs.csv instead of a table")
    parser.add_argument("--no-filter", dest="no_filter", action="store_true",
                        help="Skip MV duration/title filtering")
    args = parser.parse_args()

    print(f"Searching: \"{args.query}\" (up to {args.limit} results)...\n",
          file=sys.stderr)

    songs = search_kpop(args.query, limit=args.limit, filter_mv=not args.no_filter)

    if args.csv:
        print_csv(songs)
    else:
        print_table(songs)


if __name__ == "__main__":
    main()
