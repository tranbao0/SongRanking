"""
Command runner for the SongRanking pipeline.

Usage:
  python run.py csv
  python run.py csv --limit 10
  python run.py csv --file data/charts/kpop_alltime.csv --offline  # rebuild a chart's video from its saved CSV values with no live metadata requests (keeps chart order and rules)
  python run.py search
  python run.py search --q "blackpink songs"
  python run.py search --q "blackpink songs" --limit 10
  python run.py clean
  python run.py render-backend            # show which GPU and CPU render backends work on this machine

  python run.py sync                      # refresh channels/videos/view snapshots for active genres
  python run.py sync --genre kpop         # refresh a single genre (repeatable)
  python run.py sync --published-after 2026-12-01 --complete-history  # check recent uploads, then list every upload of channels with incomplete history
  python run.py sync-act-types            # backfill channel act types from overrides and Wikidata
  python run.py sync-act-types --genre kpop --force  # re-fetch Wikidata act types for one genre
  python run.py audit-acts                # audit song act-type and group debut-year coverage (read-only)
  python run.py audit-acts --wikidata     # same, with Wikidata debut-year proposals and disagreements

  python run.py chart --name kpop_alltime # render a named chart from data/charts.yaml
  python run.py chart --name kpop_songs_of_year --year 2025  # render a release-year chart for another year

  python run.py decouple                  # clear song groupings so they can be redone
  python run.py decouple --genre kpop     # one genre only

  python run.py regroup                   # free grouping, then CLI review
  python run.py regroup --ai              # use Gemini for uploads that need it
  python run.py regroup --genre kpop      # one genre only

  python run.py clean-db                  # back up and clean the local registry

  python run.py clean-cache               # preview rebuildable cache, unused clips, and backup cleanup (dry run)
  python run.py clean-cache --apply       # delete planned items and seed untracked raw clips

  python run.py merge-versions            # merge already-grouped remix/acoustic/language/etc. version pairs
  python run.py merge-versions --genre kpop  # one genre only

  python run.py sync-art-tracks           # discover and sync official YouTube Music Art Tracks
  python run.py discover-performances     # discover official US/global TV, award, radio, and session performances
  python run.py recheck-rejected          # attach rejected uploads that now pass the rules to existing songs
  python run.py recheck-rejected --dry-run  # show what a re-check attaches without saving it
  python run.py recheck-rejected --create-songs  # also make new songs from rejected MVs that now pass the rules

  python run.py audit                     # force a grouping-quality audit on the local working DB
  python run.py audit --prompt "..."      # same, with extra one-off instructions appended to the audit prompt

  python run.py pull                      # rebuild the local working copy from the data repo's current state
  python run.py push                      # publish the local working copy's current state to the data repo

  python run.py thumbnail --chart kpop_new_week                       # build a 1280x720 YouTube thumbnail from a chart CSV
  python run.py upload video.mp4 --title "..."                        # upload an MP4 to YouTube
  python run.py upload video.mp4 --title "..." --thumbnail thumb.jpg  # upload an MP4 and custom thumbnail to YouTube
  python run.py upload video.mp4 --title "..." --no-thumbnail         # upload an MP4 without the thumbnail found beside it
  python run.py upload video.mp4 --title "..." --tracklist-csv ... --dry-run  # preview validated metadata and chapters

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
from render.encoding import (
    RENDER_BACKENDS, describe_render_backend, detect_render_backend, resolve_encode_workers,
)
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


def _print_recheck_summary(summary: dict, *, dry_run: bool) -> None:
    def counts(bucket: dict) -> str:
        return ", ".join(f"{outcome} {bucket[outcome]}" for outcome in sorted(bucket))

    verb = "would attach" if dry_run else "attached"
    create_verb = "would create" if dry_run else "created"
    created_note = f", {summary['created']} new song(s) {create_verb}" if summary["created"] else ""
    print(
        f"  [recheck] {summary['channels_checked']} channel(s) checked, "
        f"{summary['rows_checked']} upload(s) checked, {summary['candidates']} passed the title rules, "
        f"{summary['rescued']} {verb}{created_note}."
    )
    for reason, bucket in sorted(summary["by_reason"].items()):
        print(f"    rejected for {reason}: {counts(bucket)}")
    for channel, bucket in sorted(summary["by_channel"].items()):
        print(f"    {channel}: {counts(bucket)}")
    for item in summary["attached"]:
        print(f"    {verb} {item['video_id']} to song {item['song_id']} ({item['channel']}): {item['title']}")
    for item in summary["created_songs"]:
        print(
            f"    {create_verb} song {item['song_id']} from {item['video_id']} "
            f"({item['channel']}, {item['views']:,} views): {item['title']}"
        )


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


_PLAYLIST_STATUS_LABELS = {
    "add": "ADD",
    "in_playlist": "IN PLAYLIST",
    "unmatched": "UNMATCHED",
    "ambiguous": "AMBIGUOUS",
    "skipped": "SKIPPED",
}


def _print_playlist_plan(plan: dict, *, apply: bool) -> None:
    for row in plan["rows"]:
        label = _PLAYLIST_STATUS_LABELS[row["status"]]
        target = f" -> {row['playlist']}" if row["playlist"] else ""
        reason = f" ({row['reason']})" if row["reason"] else ""
        print(f"{label:<12} {row['video_id']}  {row['privacy'] or '-':<8} {row['published_at'][:10] or '-':<10}  "
              f"{row['title']}{target}{reason}")
    counts = {key: sum(1 for row in plan["rows"] if row["status"] == key) for key in _PLAYLIST_STATUS_LABELS}
    print(
        f"\n{len(plan['rows'])} upload(s): {counts['add']} to add, {counts['in_playlist']} already in a playlist, "
        f"{counts['unmatched']} unmatched, {counts['ambiguous']} ambiguous, {counts['skipped']} skipped."
    )
    if counts["skipped"]:
        print(f"SongRanking adds only public videos to playlists. It skips {counts['skipped']} video(s) "
              "that are not public. After you publish a video, run this command again.")
    for title in plan["missing_playlists"]:
        print(f"New playlist: {title}")
    print(f"Quota: {plan['read_units']} unit(s) used to read. "
          f"{'Changes use' if apply else '--apply uses'} about {plan['apply_units']} more unit(s).")
    if not apply:
        print("No changes made. Run again with --apply to make these changes.")


def main():
    config.load_env()
    config.configure_console()
    parser = argparse.ArgumentParser(
        description="SongRanking command runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    commands = parser.add_subparsers(dest="command", required=True, help="Command to run")

    csv = commands.add_parser("csv")
    csv.add_argument("--file", metavar="CSV_PATH",
                     help="Build from a saved CSV (default: data/songs.csv).")
    csv.add_argument("--offline", action="store_true",
                     help="Use the saved CSV values and skip live metadata requests.")

    search = commands.add_parser("search")
    search.add_argument("--q", metavar="QUERY", default="kpop songs", help="Search query")
    search.add_argument("--no-filter", action="store_true", help="Skip music video duration and title filters")

    commands.add_parser("clean")
    commands.add_parser("render-backend")

    sync = commands.add_parser("sync")
    sync.add_argument("--genre", action="append", metavar="GENRE",
                      help="Genre to sync. Repeat to sync several genres. Defaults to all active genres.")
    sync.add_argument("--published-after", metavar="YYYY-MM-DD",
                      help="Only check uploads published on or after this date.")
    sync.add_argument("--complete-history", action="store_true",
                      help="After a --published-after sync, list every upload of channels with incomplete history.")
    sync.add_argument("--no-ai", action="store_true", help="Disable Gemini grouping")
    sync.add_argument("--skip-art-tracks", action="store_true", help="Skip YouTube Music Art Track sync")
    sync.add_argument("--skip-audit", action="store_true", help="Skip the grouping audit after sync")

    sync_act_types = commands.add_parser("sync-act-types")
    sync_act_types.add_argument(
        "--genre",
        action="append",
        metavar="GENRE",
        help="Genre to backfill. Repeat for several genres. Defaults to all active genres.",
    )
    sync_act_types.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch Wikidata act types even for channels that already have one.",
    )

    audit_acts = commands.add_parser("audit-acts")
    audit_acts.add_argument(
        "--genre",
        action="append",
        metavar="GENRE",
        help="Genre to audit. Repeat for several genres. Defaults to all active genres.",
    )
    audit_acts.add_argument(
        "--sample",
        type=int,
        default=20,
        help="Max unresolved shared-channel songs to list per genre (default: 20).",
    )
    audit_acts.add_argument(
        "--wikidata",
        action="store_true",
        help="Propose Wikidata debut years for undated groups and list debut_years entries that disagree.",
    )

    chart = commands.add_parser("chart")
    chart.add_argument("--name", metavar="CHART_NAME", required=True, help="Chart name from data/charts.yaml")
    chart.add_argument("--date", metavar="YYYY-MM-DD",
                       help="Target calendar date for date-scoped and window-bounded charts")
    chart.add_argument("--debut", action="store_true",
                       help="Render the first episode: no movement, view gains, or badges, each peak is its rank, "
                            "and each song has 1 month on charts")

    for render in (csv, search, chart):
        render.add_argument("--limit", type=int, help="Max songs to process")
        render.add_argument("--style", metavar="STYLE_PATH",
                            help="Style template filename or path")
        render.add_argument("--clip-duration", type=float,
                            help="Target clip duration in seconds")
        render.add_argument("--header-title", metavar="TEXT",
                            help="Header title for vertical layouts")
        render.add_argument("--intro-title", action="append", metavar="TEXT",
                            help="9:16 Shorts intro title. One value wraps to fit. "
                                 "Repeat the option to set each line")
        render.add_argument("--download-workers", type=int,
                            help=f"Concurrent yt-dlp downloads (default: {config.DEFAULT_DOWNLOAD_WORKERS})")
        render.add_argument("--encode-workers", type=int,
                            help="Concurrent ffmpeg overlay encodes (default: sized from the render backend and CPU cores)")
        render.add_argument("--render-backend", default="auto", metavar="NAME",
                            choices=("auto", "cpu", *RENDER_BACKENDS),
                            help=f"auto, cpu, or one of: {', '.join(RENDER_BACKENDS)} (default: auto)")
        render.add_argument("--no-bookends", action="store_true",
                            help="Disable long-form cold-open intro and YouTube end-screen outro")
        render.add_argument("--no-segment-cache", action="store_true",
                            help="Encode all songs again and ignore the segment cache")

    decouple = commands.add_parser("decouple")
    regroup = commands.add_parser("regroup")
    merge_versions = commands.add_parser("merge-versions")
    clean_db = commands.add_parser("clean-db")
    for grouping in (decouple, regroup, merge_versions):
        grouping.add_argument("--genre", action="append", metavar="GENRE", help="Genre to process")
    for confirm in (decouple, merge_versions, clean_db):
        confirm.add_argument("--yes", action="store_true", help="Skip confirmation")

    ai = regroup.add_mutually_exclusive_group()
    ai.add_argument("--ai", action="store_true", help="Use Gemini for grouping")
    ai.add_argument("--no-ai", action="store_false", dest="ai", help="Use free grouping only")

    sync_art_tracks = commands.add_parser("sync-art-tracks")
    recheck_rejected = commands.add_parser("recheck-rejected")
    for sub in (sync_art_tracks, recheck_rejected):
        sub.add_argument("--genre", default="kpop", metavar="GENRE", help="Genre to process (default: kpop)")
        sub.add_argument("--channel", action="append", metavar="CHANNEL_ID",
                         help="Channel ID to process. Repeat to filter to specific channels.")
    sync_art_tracks_ai = sync_art_tracks.add_mutually_exclusive_group()
    sync_art_tracks_ai.add_argument("--ai", action="store_true", help="Use Gemini for grouping")
    sync_art_tracks_ai.add_argument("--no-ai", action="store_false", dest="ai",
                                    help="Use free grouping only (default)")
    recheck_rejected.add_argument("--dry-run", action="store_true",
                                  help="Show what the re-check attaches without saving it")
    recheck_rejected.add_argument("--create-songs", action="store_true",
                                  help="Also make new songs from rejected MVs that now pass the rules")

    discover_performances = commands.add_parser("discover-performances")
    discover_performances.add_argument(
        "--genre", default="kpop", metavar="GENRE", help="Genre to process (default: kpop)",
    )
    discover_performances.add_argument(
        "--song-id", action="append", type=int, dest="song_ids", metavar="SONG_ID",
        help="Target song ID. Repeat to process specific songs.",
    )
    discover_performances.add_argument(
        "--top", type=int, metavar="N",
        help="Target the top N songs in the genre by latest cumulative views (default: 200 if no --song-id).",
    )
    discover_performances.add_argument(
        "--channel", action="append", metavar="CHANNEL_ID",
        help="Allowlisted performance channel ID to search. Repeat for specific channels.",
    )
    discover_performances.add_argument(
        "--dry-run", action="store_true",
        help="Preview discovered and admitted performances without writing to the local registry.",
    )

    audit = commands.add_parser("audit")
    audit.add_argument("--prompt", metavar="TEXT", help="Extra instructions for the grouping audit")

    commands.add_parser("pull")
    commands.add_parser("push")

    thumb = commands.add_parser("thumbnail")
    thumb.add_argument("--chart", metavar="CHART_NAME", required=True,
                       help="Chart name (e.g. kpop_new_week, kpop_alltime)")
    thumb.add_argument("--csv", metavar="CSV_PATH",
                       help="Chart CSV path (default: data/charts/<chart>.csv)")
    thumb.add_argument("--output", metavar="JPG_PATH",
                       help="Output JPEG path (default: assets/clips/<chart>/thumbnail.jpg)")
    thumb.add_argument("--date", metavar="YYYY-MM-DD",
                       help="Reference end date (YYYY-MM-DD) for thumbnail date labels")
    thumb.add_argument("--no-remote", action="store_true",
                       help="Use local cached clips only and skip the YouTube thumbnail fallback")
    thumb.add_argument("--hero", metavar="VIDEO_ID",
                       help="Show this song of the chart on the thumbnail (default: the chart setting or the auto pick)")
    thumb.add_argument("--exclude-hero", metavar="VIDEO_ID", action="append",
                       help="Never show this song on the thumbnail; repeat for more songs "
                            "(default: the chart setting)")
    thumb.add_argument("--layout", choices=("obsidian_plum_slab", "multi_face", "cobalt_slab"),
                       help="Thumbnail layout (default: the chart setting, else obsidian_plum_slab; "
                            "cobalt_slab is the old name for obsidian_plum_slab)")

    clean_cache = commands.add_parser("clean-cache")
    clean_cache_mode = clean_cache.add_mutually_exclusive_group()
    clean_cache_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview deletion candidates and sizes without modifying disk (default)",
    )
    clean_cache_mode.add_argument(
        "--apply",
        action="store_true",
        help="Delete planned items and seed untracked raw clips",
    )
    clean_cache.add_argument(
        "--unused-days",
        type=int,
        default=config.DEFAULT_UNUSED_CLIP_DAYS,
        help=f"Prune unprotected raw clips unused for at least N days (default: {config.DEFAULT_UNUSED_CLIP_DAYS})",
    )
    clean_cache.add_argument(
        "--keep-db-backups",
        type=int,
        default=config.DEFAULT_KEEP_DB_BACKUPS,
        help=f"Number of newest pre-*.db backups to keep (default: {config.DEFAULT_KEEP_DB_BACKUPS})",
    )
    clean_cache.add_argument(
        "--include-finals",
        action="store_true",
        help="Include final_compilation.mp4 files in deletion candidates",
    )
    clean_cache.add_argument(
        "--temp-dir",
        action="append",
        metavar="PATH",
        help="Disposable temp directory to scan (repeatable)",
    )
    clean_cache.add_argument(
        "--seed-usage",
        action="store_true",
        help="Record today's date in .clip_usage.json for untracked raw clips",
    )
    clean_cache.add_argument(
        "--json",
        action="store_true",
        help="Output plan/result as JSON",
    )

    upload = commands.add_parser("upload")
    upload.add_argument("video", metavar="MP4", help="Video file path")
    upload.add_argument("--title", metavar="TEXT", default=None,
                        help="Video title (optional when the chart provides a default title)")
    description = upload.add_mutually_exclusive_group()
    description.add_argument("--description", metavar="TEXT", help="Video description")
    description.add_argument("--description-file", metavar="PATH", help="UTF-8 file with the video description")
    upload.add_argument("--tracklist-csv", metavar="CSV_PATH", help="Chart CSV to use for chapters")
    upload.add_argument("--chart-name", metavar="CHART_NAME", help="Chart name from data/charts.yaml")
    upload.add_argument("--date", metavar="YYYY-MM-DD",
                        help="Target release date (YYYY-MM-DD) for chart upload metadata")
    upload.add_argument("--tags", action="append", metavar="TAGS", help="Comma-separated video tags. Repeat to add more. Without it, the upload gets search tags from the chart.")
    upload.add_argument("--category-id", metavar="ID", default="10", help="YouTube category ID (default: 10)")
    upload.add_argument("--privacy", choices=["unlisted", "private", "public"], default="unlisted",
                        help="YouTube privacy status (default: unlisted)")
    upload.add_argument("--publish-at", metavar="ISO8601", help="Publish time in ISO 8601 with a time zone")
    thumbnail_choice = upload.add_mutually_exclusive_group()
    thumbnail_choice.add_argument("--thumbnail", metavar="PATH",
                                  help="Custom thumbnail image (.jpg, .jpeg, or .png, <= 2 MB). "
                                       "Default: the thumbnail beside a landscape video")
    thumbnail_choice.add_argument("--no-thumbnail", action="store_true",
                                  help="Upload without a custom thumbnail")
    playlist_choice = upload.add_mutually_exclusive_group()
    playlist_choice.add_argument("--playlist", metavar="NAME",
                                 help="Add a public video to this playlist. Default: the chart's playlist in data/charts.yaml")
    playlist_choice.add_argument("--no-playlist", action="store_true",
                                 help="Upload without adding the video to a playlist")
    upload.add_argument("--client-secret", metavar="PATH", type=Path, help="Google OAuth desktop credentials file")
    upload.add_argument("--dry-run", action="store_true", help="Validate and show the upload details")

    playlists = commands.add_parser("playlists")
    playlists_mode = playlists.add_mutually_exclusive_group()
    playlists_mode.add_argument("--dry-run", action="store_true",
                                help="Show which uploads go to which playlist and change nothing (default)")
    playlists_mode.add_argument("--apply", action="store_true",
                                help="Create the missing playlists and add the matched public uploads to them")
    playlists.add_argument("--client-secret", metavar="PATH", type=Path, help="Google OAuth desktop credentials file")

    for dated_command in (chart, thumb, upload):
        dated_command.add_argument("--allow-incomplete-date", action="store_true",
                                   help="Allow a completed-day chart to use today or a future date")
    for yearly_command in (chart, thumb):
        yearly_command.add_argument("--year", type=int, metavar="YYYY",
                                    help="Release year for a release-year chart (default: the chart's own)")

    args = parser.parse_args()

    if args.command == "render-backend":
        for name in RENDER_BACKENDS:
            print(f"{name:20} {'works' if detect_render_backend(name) == name else 'unavailable'}")
        codec = detect_render_backend()
        print(f"\n{describe_render_backend(codec)}, {resolve_encode_workers(None, codec)} encode workers")
        return

    if args.command == "thumbnail":
        from charts import chart_csv_path, load_definition, resolve_chart_target_date
        from render import thumbnail as thumbnail_mod

        try:
            definition = load_definition(args.chart.strip().lower(), allow_unknown=True, release_year=args.year)
            chart_csv = chart_csv_path(args.chart, definition)
            csv_path = Path(args.csv) if args.csv else chart_csv
            output_path = Path(args.output) if args.output else (config.CLIPS_DIR / chart_csv.stem / "thumbnail.jpg")
            reference_date = resolve_chart_target_date(
                definition, args.date, allow_incomplete_date=args.allow_incomplete_date,
            )
            saved = thumbnail_mod.generate_chart_thumbnail_from_csv(
                csv_path,
                output_path,
                chart_name=args.chart,
                allow_remote=not args.no_remote,
                reference_date=reference_date,
                allow_incomplete_date=args.allow_incomplete_date,
                thumbnail_hero=definition.get("thumbnail_hero", "top"),
                hero_video_id=args.hero,
                hero_exclude=args.exclude_hero,
                layout=args.layout,
            )
        except (ValueError, FileNotFoundError) as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

        size_kb = saved.stat().st_size / 1024.0
        print(f"Thumbnail saved -> {saved} ({size_kb:.1f} KB)")
        return

    if args.command == "upload":
        from shared import youtube_upload

        try:
            result = youtube_upload.upload_video(
                args.video,
                title=args.title,
                description=args.description,
                description_file=args.description_file,
                tracklist_csv=args.tracklist_csv,
                chart_name=args.chart_name,
                target_date=args.date,
                allow_incomplete_date=args.allow_incomplete_date,
                tags=args.tags,
                category_id=args.category_id,
                privacy=args.privacy,
                publish_at=args.publish_at,
                thumbnail_path=args.thumbnail,
                auto_thumbnail=not args.no_thumbnail,
                dry_run=args.dry_run,
                client_secret_path=args.client_secret,
                playlist=args.playlist,
                file_in_playlist=not args.no_playlist,
            )
        except (ValueError, FileNotFoundError, youtube_upload.AuthorizationTimeoutError) as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

        if args.dry_run:
            for notice in result.get("notices", []):
                print(notice, file=sys.stderr)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if args.command == "playlists":
        from googleapiclient.errors import HttpError

        from shared import youtube_playlists, youtube_upload

        try:
            service = youtube_upload.get_authenticated_service(
                client_secret_path=args.client_secret, need_playlists=True,
            )
            plan = youtube_playlists.plan_organize(service)
        except (ValueError, FileNotFoundError, RuntimeError, PermissionError, HttpError,
                youtube_upload.AuthorizationTimeoutError) as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        _print_playlist_plan(plan, apply=args.apply)
        if not args.apply:
            return
        outcome = youtube_playlists.apply_organize(service, plan)
        skipped = sum(1 for row in plan["rows"] if row["status"] == "skipped")
        print(f"Created {len(outcome['created'])} playlist(s). Added {len(outcome['added'])} video(s). "
              f"Skipped {skipped} video(s) that are not public.")
        for error in outcome["errors"]:
            print(f"Error: {error}", file=sys.stderr)
        if outcome["errors"]:
            sys.exit(1)
        return

    if args.command == "sync":
        from registry import art_tracks, db, discovery, catalog, snapshot, grouping_audit
        from shared import gemini_client

        try:
            published_after = catalog._validate_published_after(args.published_after)
        except ValueError as e:
            sync.error(str(e))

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

        # A sync with no date cutoff already walks every incomplete history in full.
        if args.complete_history and published_after is not None:
            print("Listing every upload of channels with incomplete history...")
            history_count = catalog.sync_videos(genres=genres, history_only=True, use_ai=not args.no_ai)
            print(f"  {history_count} video(s) upserted")

        print("Re-checking rejected uploads against changed rules...")
        for genre in genres:
            recheck = catalog.recheck_rejected_videos(genre, stale_only=True)
            print(
                f"  {genre}: {recheck['channels_checked']} channel(s) checked, "
                f"{recheck['rescued']} upload(s) attached"
            )

        if not args.skip_art_tracks:
            print("Syncing YouTube Music Art Tracks...")
            for genre in genres:
                art_summary = art_tracks.sync_art_tracks(genre, use_ai=False, max_releases=3)
                print(
                    f"  {genre}: {art_summary['channels_checked']} channel(s) checked, "
                    f"{art_summary['added']} added, {art_summary['unmatched']} unmatched, "
                    f"{art_summary['rejected']} rejected"
                )

        print("Taking view snapshot...")
        snapshot_count = sum(snapshot.take_snapshot(genre=g) for g in genres)
        print(f"  {snapshot_count} snapshot row(s) inserted")

        if not args.skip_audit:
            grouping_audit.audit_after_sync(audit_snapshot)

        print("Pushing updated registry to the data repo...")
        db.push_from_local()
        return

    if args.command == "sync-act-types":
        from contextlib import closing
        from registry import db, discovery

        changed = False
        with closing(db.get_connection()) as conn:
            genres = args.genre
            if not genres:
                genres = [
                    row[0]
                    for row in conn.execute("SELECT DISTINCT genre FROM channels ORDER BY genre")
                ]
            for genre in genres:
                stats = discovery.sync_act_types(conn, genre=genre, force=args.force)
                conn.commit()
                if stats["updated"] > 0:
                    changed = True
                print(
                    f"  {genre}: {stats['updated']} channel(s) updated "
                    f"({stats['from_wikidata']} from Wikidata, "
                    f"{stats['from_overrides']} from overrides)"
                )
        _print_push_reminder(changed)
        return

    if args.command == "audit-acts":
        import sqlite3
        from contextlib import closing
        from registry import act_classifier, db
        from registry.providers import wikidata

        db_path = db.LOCAL_WORKING_DB_PATH
        if not db_path.exists():
            print(f"Error: Registry DB not found at {db_path}", file=sys.stderr)
            sys.exit(1)
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            results = act_classifier.audit_acts(
                conn,
                genres=args.genre,
                sample_limit=args.sample,
                wikidata_years=wikidata.fetch_start_years if args.wikidata else None,
            )
        print(act_classifier.format_audit_report(results))
        if any(stats.get("status") != "ok" for stats in results.values()):
            sys.exit(1)
        return

    if args.command == "decouple":
        from registry import decouple as decouple_mod

        genres = args.genre or [None]
        if len(genres) > 1:
            decouple.error("decouple takes at most one --genre")
        _print_push_reminder(decouple_mod.decouple(genre=genres[0], assume_yes=args.yes))
        return

    if args.command == "regroup":
        from registry import regroup as regroup_mod

        genres = args.genre or [None]
        if len(genres) > 1:
            regroup.error("regroup takes at most one --genre")
        _print_push_reminder(regroup_mod.regroup_all(genre=genres[0], use_ai=args.ai))
        return

    if args.command == "merge-versions":
        from registry import merge_versions as merge_versions_mod

        genres = args.genre or [None]
        if len(genres) > 1:
            merge_versions.error("merge-versions takes at most one --genre")
        _print_push_reminder(merge_versions_mod.merge_versions(genre=genres[0], assume_yes=args.yes))
        return

    if args.command == "clean-db":
        from registry import db_hygiene

        _print_push_reminder(db_hygiene.clean_db(assume_yes=args.yes))
        return

    if args.command == "sync-art-tracks":
        from registry import art_tracks

        summary = art_tracks.sync_art_tracks(
            args.genre, channel_ids=args.channel, use_ai=args.ai,
        )
        print(
            f"  [art_tracks] {summary['channels_checked']} channel(s) checked, "
            f"{summary['discovered']} candidate(s), {summary['added']} added, "
            f"{summary['unmatched']} unmatched, {summary['rejected']} rejected."
        )
        _print_push_reminder(bool(summary["added"] or summary["rejected"]))
        return

    if args.command == "discover-performances":
        from registry import performance_discovery

        summary = performance_discovery.discover_performances(
            args.genre,
            song_ids=args.song_ids,
            top=args.top,
            channel_ids=args.channel,
            dry_run=args.dry_run,
        )
        mode = " (dry run)" if args.dry_run else ""
        print(
            f"  [performance_discovery]{mode} {summary['songs_checked']} song(s), "
            f"{summary['channels_checked']} channel(s), {summary['candidates']} found, "
            f"{summary['admitted']} admitted, {summary['blocked']} blocked, "
            f"{summary['added']} added, {len(summary['errors'])} error(s)."
        )
        for cid, stats in summary["by_channel"].items():
            if stats["found"] or stats["admitted"] or stats["blocked"]:
                print(
                    f"    {stats['display_name']} ({cid}): "
                    f"found={stats['found']} admitted={stats['admitted']} "
                    f"blocked={stats['blocked']} known={stats['already_known']}"
                )
        for bucket, items in sorted(summary["admitted_by_bucket"].items()):
            print(f"    [{bucket}] ({len(items)} admitted):")
            for item in sorted(items, key=lambda x: -x["views"])[:20]:
                print(
                    f"      {item['video_id']} | song={item['song_id']} | "
                    f"{item['views']:,} views | {item['channel_name']} | {item['title']}"
                )
        if not args.dry_run:
            _print_push_reminder(bool(summary["added"]))
        return

    if args.command == "recheck-rejected":
        from registry import catalog

        summary = catalog.recheck_rejected_videos(
            args.genre, channel_ids=args.channel, dry_run=args.dry_run, create_songs=args.create_songs,
        )
        _print_recheck_summary(summary, dry_run=args.dry_run)
        if not args.dry_run:
            _print_push_reminder(bool(summary["rescued"] or summary["created"]))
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

    if args.command == "clean-cache":
        from shared import cache_cleanup

        if args.dry_run and args.seed_usage:
            clean_cache.error("--dry-run cannot be combined with --seed-usage")
        temp_dirs = [Path(p) for p in args.temp_dir] if args.temp_dir else None
        try:
            plan = cache_cleanup.plan_cleanup(
                unused_days=args.unused_days,
                keep_db_backups=args.keep_db_backups,
                include_finals=args.include_finals,
                temp_dirs=temp_dirs,
            )
        except ValueError as e:
            clean_cache.error(str(e))
        result = cache_cleanup.apply_cleanup(
            plan,
            dry_run=not args.apply,
            seed_usage=args.seed_usage,
        )
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(cache_cleanup.format_plan_report(plan, result))
        return

    offline = args.command == "csv" and args.offline
    if args.command != "chart":
        ensure_yt_dlp_up_to_date(offline=offline)

    if args.command == "clean":
        run_pipeline(clean_titles=True)
        return

    download_workers = (
        args.download_workers
        if args.download_workers is not None
        else config.DEFAULT_DOWNLOAD_WORKERS
    )
    encode_workers = args.encode_workers

    render_overrides = {}
    if args.style is not None:
        render_overrides["style_path"] = args.style
    if args.clip_duration is not None:
        render_overrides["clip_duration"] = args.clip_duration
    if args.header_title is not None:
        render_overrides["header_title"] = args.header_title
    if args.intro_title is not None:
        lines = args.intro_title
        render_overrides["intro_title"] = lines[0] if len(lines) == 1 else lines
    if getattr(args, "no_bookends", False):
        render_overrides["bookends"] = False
    if getattr(args, "no_segment_cache", False):
        render_overrides["segment_cache"] = False
    if getattr(args, "render_backend", "auto") != "auto":
        render_overrides["render_backend"] = args.render_backend

    if args.command == "csv":
        run_pipeline(
            limit=args.limit,
            download_workers=download_workers,
            encode_workers=encode_workers,
            csv_file=args.file,
            offline=args.offline,
            **render_overrides,
        )

    elif args.command == "search":
        run_pipeline(
            search=args.q,
            limit=args.limit,
            no_filter=args.no_filter,
            download_workers=download_workers,
            encode_workers=encode_workers,
            **render_overrides,
        )

    elif args.command == "chart":
        from charts import load_definition, resolve_chart_target_date

        if not args.name:
            chart.error("chart mode requires --name (see data/charts.yaml)")
        try:
            target_date = resolve_chart_target_date(
                load_definition(args.name, release_year=args.year), args.date,
                allow_incomplete_date=args.allow_incomplete_date,
            )
            ensure_yt_dlp_up_to_date(offline=offline)
            run_pipeline(
                chart_name=args.name,
                limit=args.limit,
                download_workers=download_workers,
                encode_workers=encode_workers,
                target_date=target_date,
                allow_incomplete_date=args.allow_incomplete_date,
                release_year=args.year,
                debut=args.debut,
                **render_overrides,
            )
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    shutdown.install()
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
        sys.exit(130)
