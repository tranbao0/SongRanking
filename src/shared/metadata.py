import concurrent.futures
import json
import re
import subprocess
import threading
from datetime import date

from shared import shutdown
from shared.ytdlp_throttle import YtdlpErrorKind, classify_ytdlp_error, is_not_aired, run_ytdlp

_lookup_state = threading.local()


def clear_last_lookup_errors() -> None:
    _lookup_state.errors = []


def get_last_lookup_errors() -> list[str]:
    return list(getattr(_lookup_state, "errors", ()))

# yt-dlp's fatal line looks like "ERROR: [youtube] <video_id>: <reason>" -
# the ID makes every video's message unique text, which would otherwise
# defeat grouping identical failures (e.g. a bot-check wall hit by
# thousands of videos in the same run) into one line.
_ERROR_ID_PREFIX_RE = re.compile(r"^ERROR:\s*\[\w+\]\s*[\w-]+:\s*")


def _error_reason(e: subprocess.CalledProcessError) -> str:
    """The last ERROR line of yt-dlp's stderr, with the per-video ID
    stripped so identical failures group together - falls back to
    whatever the process printed last, or str(e), if there's no ERROR
    line to find (e.g. it was killed rather than exiting cleanly)."""
    lines = [ln.strip() for ln in (e.stderr or "").splitlines() if ln.strip()]
    for line in reversed(lines):
        if line.startswith("ERROR:"):
            return _ERROR_ID_PREFIX_RE.sub("", line)
    return lines[-1] if lines else str(e)


def fetch_metadata(url):
    """Return view count, duration, and release date/year from a YouTube URL."""
    result = run_ytdlp("--dump-json", "--no-playlist", url)
    data = json.loads(result.stdout)

    views = data.get("view_count") or 0

    upload_date = data.get("upload_date") or ""   # YYYYMMDD string
    if len(upload_date) == 8:
        release_date = date(int(upload_date[:4]), int(upload_date[4:6]), int(upload_date[6:8]))
    else:
        release_date = date.today()
    release_year = release_date.year

    # Count the release year itself as year 1 on chart
    years_on_chart = max(1, date.today().year - release_year + 1)

    return {
        "title": data.get("title") or "",
        "channel_id": data.get("channel_id") or "",
        "views": views,
        "duration": int(data.get("duration") or 0),
        "release_year": release_year,
        "release_date": release_date.strftime("%Y.%m.%d"),
        "published_at": f"{release_date.isoformat()}T00:00:00Z",
        "years_on_chart": years_on_chart,
        # Same shape as the API backend's _meta_from_item - see its
        # docstring for why this rides along rather than costing a
        # separate fetch, and why it's never used to decide a match itself.
        "tags": data.get("tags") or [],
        "description": data.get("description") or "",
        "contains_synthetic_media": bool(data.get("contains_synthetic_media")),
        "live_broadcast": _live_broadcast(data),
    }


def _live_broadcast(data: dict) -> str:
    """yt-dlp's live_status in the API's liveBroadcastContent values."""
    status = data.get("live_status")
    if status is None:
        return "live" if data.get("is_live") else "none"
    return {"is_upcoming": "upcoming", "is_live": "live"}.get(status, "none")


def batch_fetch_metadata(urls, max_workers: int = 8, on_result=None) -> dict:
    """
    Fetch metadata for many videos concurrently via yt-dlp.

    yt-dlp has no batch endpoint, so each URL is still its own subprocess -
    but running them on a thread pool instead of one at a time means the
    wall-clock cost is ~len(urls)/max_workers subprocess calls instead of
    len(urls), which matters once lists run into the hundreds. Actual
    launches are paced by the shared throttle regardless of max_workers, so a
    higher worker count buys overlap on each call's network wait rather
    than a higher burst rate.

    If given, on_result(url, meta) is called (on this thread) as each
    video finishes, before this function returns - lets a caller like
    snapshot.take_snapshot persist progress as it arrives instead of
    losing an entire long, throttle-paced batch if the run is killed
    partway through.

    Returns {url: meta_dict}. URLs that fail to fetch are omitted, and
    reported once as a single grouped summary at the end (by distinct
    failure reason) rather than one line per video - a systemic failure
    like a bot-check wall hits every video in the batch identically, and
    a thousand copies of the same line would drown out everything else.
    """
    clear_last_lookup_errors()
    if shutdown.requested():
        return {}
    total = len(urls)
    # Only large batches need a progress trickle - without one, a bulk
    # fallback (thousands of videos, paced by the shared yt-dlp throttle)
    # can run silently for a long time and look hung.
    log_interval = max(1, total // 20)

    results = {}
    failures: dict[str, int] = {}
    lookup_errors: list[str] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_url = {pool.submit(fetch_metadata, url): url for url in urls}
        for future in concurrent.futures.as_completed(future_to_url):
            url = future_to_url[future]
            try:
                meta = future.result()
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired,
                    RuntimeError, OSError, ValueError) as error:
                reason = (_error_reason(error) if isinstance(error, subprocess.CalledProcessError)
                          else str(error))
                failures[reason] = failures.get(reason, 0) + 1
                # A Premiere that has not aired is unresolved, so callers retry it later.
                if is_not_aired(reason) or classify_ytdlp_error(reason) is not YtdlpErrorKind.TERMINAL:
                    lookup_errors.append(reason)
            else:
                results[url] = meta
                if on_result:
                    on_result(url, meta)
            if shutdown.requested():
                for pending in future_to_url:
                    pending.cancel()
                break
            done += 1
            if total > 40 and done % log_interval == 0:
                print(f"    ...{done}/{total} video(s) processed via yt-dlp")

    _lookup_state.errors = lookup_errors

    if failures:
        failed_total = sum(failures.values())
        print(f"    WARNING: {failed_total}/{total} video(s) failed via yt-dlp, skipped. Reason(s):")
        for reason, count in sorted(failures.items(), key=lambda kv: -kv[1]):
            print(f"      {count}x {reason}")

    print(f"    Fetched metadata for {len(results)}/{total} video(s) via yt-dlp.")
    return results


if __name__ == "__main__":
    import sys
    url = sys.argv[1] if len(sys.argv) > 1 else "https://www.youtube.com/watch?v=IHNzOHi8sJs"
    import json as _json
    print(_json.dumps(fetch_metadata(url), indent=2))
