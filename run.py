"""
Command runner for the SongRanking pipeline.

Usage:
  python run.py csv
  python run.py csv --limit 10
  python run.py csv --file data/charts/kpop_alltime.csv --offline  # rebuild a chart's video from its saved CSV with no network/API calls (keeps chart order and rules)
  python run.py search
  python run.py search --q "blackpink songs"
  python run.py search --q "blackpink songs" --limit 10
  python run.py clean

  python run.py sync                      # refresh channels/videos/view snapshots for active genres
  python run.py sync --genre kpop         # refresh a single genre (repeatable)

  python run.py chart --name kpop_alltime # render a named chart from data/charts.yaml

  python run.py decouple                  # clear song groupings so they can be redone
  python run.py decouple --genre kpop     # one genre only

  python run.py regroup                   # free grouping, then CLI review
  python run.py regroup --ai              # use Gemini for uploads that need it
  python run.py regroup --genre kpop      # one genre only

  python run.py clean-db                  # back up and clean the local registry

  python run.py merge-versions            # merge already-grouped remix/acoustic/language/etc. version pairs
  python run.py merge-versions --genre kpop  # one genre only

  python run.py audit                     # force a grouping-quality audit on the local working DB
  python run.py audit --prompt "..."      # same, with extra one-off instructions appended to the audit prompt

  python run.py pull                      # rebuild the local working copy from the data repo's current state
  python run.py push                      # publish the local working copy's current state to the data repo

Only `sync`, `pull`, and `push` reach the data repo; every other command
that uses the registry works on the local working copy only.

To stop a run, press Ctrl+C once and let it wrap up the current step
(finishes any in-flight git commit/push so the data repo is never left
half-written). Press Ctrl+C again to force an immediate exit - that also
force-kills helper subprocesses (ffmpeg / yt-dlp children) so they aren't
left orphaned. Don't kill python.exe from Task Manager or `taskkill`
while a `sync`/`push`/`pull` is running - that skips this entirely.
"""

import argparse
import json
import re
import sys
import time
import urllib.request
from http.client import HTTPException
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from render.pipeline import run_pipeline
from shared import config, shutdown

_YT_DLP_CHECK_CACHE = config.YT_DLP_CHECK_CACHE
_YT_DLP_CHECK_INTERVAL = 24 * 60 * 60  # re-check at most once/day
_PUSH_REMINDER = (
    "Local working copy updated - not pushed. Review the result, then "
    "`python run.py push` when you're ready to publish it to the data repo."
)
_AUDIT_PUSH_REMINDER = (
    "Audit ran on the local working copy and nothing was pushed; "
    "run `python run.py push` to publish its changes if it made any."
)


def _print_push_reminder(changed: bool) -> None:
    if changed:
        print(_PUSH_REMINDER)


def _release_parts(version: str) -> tuple[int, ...]:
    # Compares only the numeric release, so "2026.10.26.post1" or ".dev0" builds still parse.
    match = re.match(r"\d+(?:\.\d+)*", version)
    if match is None:
        raise ValueError(version)
    return tuple(map(int, match.group().split(".")))


def ensure_yt_dlp_up_to_date(offline: bool = False):
    """Print a manual upgrade command when PyPI has a newer release."""
    if offline:
        return
    try:
        checked_at = json.loads(_YT_DLP_CHECK_CACHE.read_text(encoding="utf-8"))["checked_at"]
        if 0 <= time.time() - checked_at < _YT_DLP_CHECK_INTERVAL:
            return
    except (OSError, ValueError, TypeError, KeyError):
        pass

    try:
        with urllib.request.urlopen("https://pypi.org/pypi/yt-dlp/json", timeout=5) as response:
            latest = json.load(response)["info"]["version"]
        installed = metadata.version("yt-dlp")
        latest_parts = _release_parts(latest)
        installed_parts = _release_parts(installed)
    except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError):
        return

    try:
        _YT_DLP_CHECK_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _YT_DLP_CHECK_CACHE.write_text(
            json.dumps({"checked_at": time.time(), "latest_version": latest}), encoding="utf-8",
        )
    except OSError:
        pass
    if latest_parts > installed_parts:
        print(f'[yt-dlp] Update available: {installed} -> {latest} '
              '(run: pip install -U "yt-dlp[default,deno]")')


def main():
    config.load_env()
    config.configure_console()
    parser = argparse.ArgumentParser(
        description="SongRanking command runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "command",
        choices=["csv", "search", "clean", "sync", "chart", "decouple", "regroup", "merge-versions",
                 "clean-db", "audit", "pull", "push"],
        help="Command to run",
    )
    parser.add_argument("--yes", action="store_true",
                        help="Skip confirmation for decouple, merge-versions, or clean-db")
    parser.add_argument("--ai", action="store_true", help="Use Gemini for regroup")
    parser.add_argument("--q", metavar="QUERY", default="kpop songs",
                        help='Search query (search mode only, default: "kpop songs")')
    parser.add_argument("--genre", action="append", metavar="GENRE",
                        help="Genre to scope to (sync/decouple/regroup/merge-versions modes; "
                             "repeatable for sync, which defaults to active genres)")
    parser.add_argument("--name", metavar="CHART_NAME",
                        help="Chart to compute, from data/charts.yaml (chart mode only)")
    parser.add_argument("--file", metavar="CSV_PATH",
                        help="CSV to build from (csv mode only; default: data/songs.csv). "
                             "A chart state file under data/charts/ keeps that chart's saved order and rules.")
    parser.add_argument("--offline", action="store_true",
                        help="csv mode only: skip the live metadata fetch and build straight "
                             "from the CSV's own last-saved values (rank/views won't be refreshed). "
                             "chart mode does this automatically if it can't reach the registry/YouTube.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max songs to process")
    parser.add_argument("--no-filter", dest="no_filter", action="store_true",
                        help="Skip MV duration/title filtering (search mode only)")
    parser.add_argument("--download-workers", type=int, default=config.DEFAULT_DOWNLOAD_WORKERS,
                        help=f"Concurrent yt-dlp downloads (default: {config.DEFAULT_DOWNLOAD_WORKERS})")
    parser.add_argument("--encode-workers", type=int, default=3,
                        help="Concurrent ffmpeg overlay encodes (default: 3)")
    parser.add_argument("--prompt", metavar="TEXT",
                        help="Extra instructions to append to this run's audit prompt "
                             "(audit mode only, e.g. --prompt \"only look at channel X\")")
    parser.add_argument("--published-after", metavar="YYYY-MM-DD", default=None,
                        help="Only walk uploads published on or after YYYY-MM-DD (sync mode only)")
    parser.add_argument("--no-ai", action="store_true",
                        help="Disable Gemini grouping during sync (sync mode only)")
    parser.add_argument("--skip-audit", action="store_true",
                        help="Skip the post-sync grouping audit (sync mode only)")
    args = parser.parse_args()

    if args.command == "sync":
        from registry import db, discovery, catalog, snapshot, grouping_audit
        from shared import gemini_client

        try:
            published_after = catalog._validate_published_after(args.published_after)
        except ValueError as e:
            parser.error(str(e))

        # A long-running sync only ever reads GEMINI_API_KEY once, at
        # process start - editing .env mid-run has no effect until the
        # process is restarted. Printed once here, up front, so that's
        # never something to infer from behavior later in the run.
        if args.no_ai:
            print("  AI grouping (Gemini): disabled via --no-ai")
        elif gemini_client.is_available():
            print("  AI grouping (Gemini): enabled")

        # Steps 1 and 3 are the only git operations against the data repo
        # in this whole command - see db.py's module docstring. Everything
        # between them (discovery, catalog, snapshot, the audit agent)
        # reads/writes the local working copy pull_to_local() just seeded,
        # at local-disk speed.
        print("Fetching current registry from the data repo...")
        db.pull_to_local()

        genres = args.genre
        if not genres:
            conn = db.get_connection()
            try:
                genres = [row[0] for row in conn.execute("SELECT DISTINCT genre FROM channels ORDER BY genre")]
            finally:
                conn.close()
            if genres:
                print("  Syncing active genres. Use --genre <name> to add a genre.")
            else:
                genres = discovery.KNOWN_GENRES
        print(f"Syncing channels for: {', '.join(genres)}")

        audit_snapshot = None if args.skip_audit else grouping_audit.snapshot_before_sync()

        channel_counts = discovery.sync_channels(genres)
        for genre, count in channel_counts.items():
            print(f"  {genre}: {count} channel(s)")

        print("Syncing video catalog...")
        video_count = catalog.sync_videos(
            genres=genres,
            published_after=published_after,
            use_ai=not args.no_ai,
        )
        print(f"  {video_count} video(s) upserted")

        print("Taking view snapshot...")
        snapshot_count = sum(snapshot.take_snapshot(genre=g) for g in genres)
        print(f"  {snapshot_count} snapshot row(s) inserted")

        if not args.skip_audit:
            grouping_audit.audit_after_sync(audit_snapshot)

        print("Pushing updated registry to the data repo...")
        db.push_from_local()
        return

    if args.command == "decouple":
        from registry import decouple as decouple_mod

        genres = args.genre or [None]
        if len(genres) > 1:
            parser.error("decouple takes at most one --genre")
        _print_push_reminder(decouple_mod.decouple(genre=genres[0], assume_yes=args.yes))
        return

    if args.command == "regroup":
        from registry import regroup as regroup_mod

        genres = args.genre or [None]
        if len(genres) > 1:
            parser.error("regroup takes at most one --genre")
        _print_push_reminder(regroup_mod.regroup_all(genre=genres[0], use_ai=args.ai))
        return

    if args.command == "merge-versions":
        from registry import merge_versions

        genres = args.genre or [None]
        if len(genres) > 1:
            parser.error("merge-versions takes at most one --genre")
        _print_push_reminder(merge_versions.merge_versions(genre=genres[0], assume_yes=args.yes))
        return

    if args.command == "clean-db":
        from registry import db_hygiene

        _print_push_reminder(db_hygiene.clean_db(assume_yes=args.yes))
        return

    if args.command == "audit":
        from registry import grouping_audit

        if grouping_audit.run_manual_audit(extra_instructions=args.prompt):
            print(_AUDIT_PUSH_REMINDER)
        return

    if args.command == "pull":
        from registry import db

        print("Rebuilding the local working copy from the data repo's current state...")
        db.pull_to_local()
        print(f"  Local working copy updated at {db.LOCAL_WORKING_DB_PATH}")
        return

    if args.command == "push":
        from registry import db

        print("Publishing the local working copy's current state to the data repo...")
        db.push_from_local()
        print("  Done.")
        return

    offline = args.command == "csv" and args.offline
    ensure_yt_dlp_up_to_date(offline=offline)

    if args.command == "csv":
        run_pipeline(
            limit=args.limit,
            download_workers=args.download_workers,
            encode_workers=args.encode_workers,
            csv_file=args.file,
            offline=args.offline,
        )

    elif args.command == "search":
        run_pipeline(
            search=args.q,
            limit=args.limit,
            no_filter=args.no_filter,
            download_workers=args.download_workers,
            encode_workers=args.encode_workers,
        )

    elif args.command == "clean":
        run_pipeline(clean_titles=True)

    elif args.command == "chart":
        if not args.name:
            parser.error("chart mode requires --name (see data/charts.yaml)")
        run_pipeline(
            chart_name=args.name,
            limit=args.limit,
            download_workers=args.download_workers,
            encode_workers=args.encode_workers,
        )


if __name__ == "__main__":
    shutdown.install()
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
        sys.exit(130)
