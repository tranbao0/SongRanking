"""
Dry-run-first cache hygiene planner and executor for render intermediates,
unused raw clips, older registry backups, disposable temp folders, and
opt-in final compilations.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

from render import encoding
from shared import config
from shared.youtube_api import extract_video_id

_DB_BACKUP_TS_RE = re.compile(r"^registry\.(\d{8}-\d{6}(?:-\d{6})?)\.pre-.+\.db$")


@dataclass
class CleanupItem:
    category: str
    path: Path
    size_bytes: int
    is_dir: bool = False
    video_id: str | None = None
    reason: str = ""


@dataclass
class CleanupPlan:
    intermediates: list[CleanupItem]
    unused_raw_clips: list[CleanupItem]
    untracked_raw_ids: list[str]
    untracked_raw_bytes: int
    db_backups: list[CleanupItem]
    temp_dirs: list[CleanupItem]
    finals: list[CleanupItem]
    include_finals: bool
    unused_days: int
    keep_db_backups: int
    protected_video_ids: set[str]
    raw_cache_dir: Path | None = None
    unused_segments: list[CleanupItem] = field(default_factory=list)

    @property
    def deletion_items(self) -> list[CleanupItem]:
        items = [
            *self.intermediates,
            *self.unused_raw_clips,
            *self.unused_segments,
            *self.db_backups,
            *self.temp_dirs,
        ]
        if self.include_finals:
            items.extend(self.finals)
        return items

    @property
    def total_delete_bytes(self) -> int:
        return sum(item.size_bytes for item in self.deletion_items)


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024 ** 3:
        return f"{size_bytes / (1024 ** 2):.1f} MB"
    return f"{size_bytes / (1024 ** 3):.2f} GB"


_STUDIO_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def is_render_intermediate_name(name: str) -> bool:
    lower = name.lower()
    if lower.endswith(".mp4"):
        return (
            lower.startswith("seg_")
            or lower.startswith("trans_")
            or lower.startswith("intro_raw_")
            or lower.startswith("studio_raw_")
            or lower.startswith("studio_intro_raw_")
            or (".tmp." in lower and "studio_" in lower)
            or lower == "outro.mp4"
            or lower.startswith("outro_")
        )
    if lower.endswith(".mov"):
        return lower.startswith("intro_")
    return False


def _is_audio_cache_intermediate(name: str) -> bool:
    lower = name.lower()
    return (
        lower.endswith(".part")
        or lower.endswith(".ytdl")
        or lower.endswith(".tmp")
        or ".tmp." in lower
    )


def _studio_cache_video_id(name: str) -> str | None:
    lower = name.lower()
    if lower.startswith("studio_map_") and lower.endswith(".json"):
        vid = name[len("studio_map_") : -len(".json")]
    elif lower.startswith("studio_") and lower.endswith(".m4a"):
        vid = name[len("studio_") : -len(".m4a")]
    else:
        return None
    return vid if _STUDIO_ID_RE.match(vid) else None


def _studio_map_audio_id(path: Path) -> str | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    audio_id = (payload.get("audio_id") or "").strip()
    if audio_id and _STUDIO_ID_RE.match(audio_id):
        return audio_id
    audio_url = (payload.get("audio_url") or "").strip()
    if audio_url:
        try:
            return extract_video_id(audio_url)
        except ValueError:
            return None
    return None


def _is_raw_staging_or_part(name: str) -> bool:
    lower = name.lower()
    return (
        ".download.tmp." in lower
        or ".upgrade.tmp." in lower
        or ".shift.tmp." in lower
        or lower.endswith(".part")
    )


def _raw_cache_video_id(name: str) -> str | None:
    if name in (config.CLIP_USAGE_FILENAME, config.CLIP_USAGE_LOCK_FILENAME) or _is_raw_staging_or_part(name):
        return None
    lower = name.lower()
    if lower.endswith(".quality.json"):
        stem = name[: -len(".quality.json")]
        return encoding.video_id_from_raw_path(stem) if stem else None
    if lower.endswith(".window"):
        stem = name[: -len(".window")]
        return encoding.video_id_from_raw_path(stem) if stem else None
    if lower.endswith(".mp4"):
        vid = encoding.video_id_from_raw_path(name)
        return vid or None
    return None


def _is_older_than_grace(path: Path, now_ts: float, grace_seconds: float) -> bool:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return False
    return (now_ts - mtime) >= grace_seconds


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _dir_size(path: Path) -> int:
    total = 0
    for root, _, filenames in os.walk(path, followlinks=False):
        root_path = Path(root)
        for filename in filenames:
            candidate = root_path / filename
            if candidate.is_symlink():
                continue
            total += _file_size(candidate)
    return total


def _db_backup_sort_key(path: Path) -> tuple[int, float, str]:
    match = _DB_BACKUP_TS_RE.match(path.name)
    if match:
        raw_ts = match.group(1)
        fmt = "%Y%m%d-%H%M%S-%f" if len(raw_ts) > 15 else "%Y%m%d-%H%M%S"
        try:
            return (1, datetime.strptime(raw_ts, fmt).timestamp(), path.name)
        except ValueError:
            pass
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return (0, mtime, path.name)


def collect_protected_video_ids(charts_dir: Path, songs_csv: Path | None) -> set[str]:
    protected: set[str] = set()
    csv_paths: list[Path] = []
    if charts_dir and Path(charts_dir).is_dir():
        csv_paths.extend(sorted(Path(charts_dir).glob("*.csv")))
    if songs_csv is not None and Path(songs_csv).is_file():
        csv_paths.append(Path(songs_csv))

    for csv_path in csv_paths:
        try:
            with open(csv_path, encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                for row in reader:
                    for col in ("url", "audio_url"):
                        url = (row.get(col) or "").strip()
                        if not url:
                            continue
                        try:
                            protected.add(extract_video_id(url))
                        except ValueError:
                            continue
        except (OSError, UnicodeError, csv.Error):
            continue
    return protected


def default_temp_dirs() -> list[Path]:
    candidates: list[Path] = []
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        candidates.append(Path(local_app_data) / "Temp" / "top20check")
    candidates.append(Path.home() / "AppData" / "Local" / "Temp" / "top20check")

    found: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        found.append(candidate)
    return found


def _validate_temp_dir(path: Path, forbidden: Iterable[Path]) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved == resolved.parent:
        raise ValueError(f"Refusing filesystem root as temp directory: {path}")
    if resolved == Path.home().resolve():
        raise ValueError(f"Refusing home directory as temp directory: {path}")
    for blocked in forbidden:
        blocked_resolved = Path(blocked).expanduser().resolve()
        if (
            resolved == blocked_resolved
            or resolved in blocked_resolved.parents
            or blocked_resolved in resolved.parents
        ):
            raise ValueError(f"Refusing protected path as temp directory: {path}")
    return resolved


def plan_cleanup(
    *,
    clips_dir: Path | None = None,
    raw_cache_dir: Path | None = None,
    data_dir: Path | None = None,
    charts_dir: Path | None = None,
    songs_csv: Path | None = None,
    unused_days: int = config.DEFAULT_UNUSED_CLIP_DAYS,
    keep_db_backups: int = config.DEFAULT_KEEP_DB_BACKUPS,
    include_finals: bool = False,
    temp_dirs: list[Path] | None = None,
    segment_cache_dir: Path | None = None,
    today: date | None = None,
    staging_grace_seconds: float = 3600.0,
    now_ts: float | None = None,
) -> CleanupPlan:
    if not isinstance(unused_days, int) or isinstance(unused_days, bool) or unused_days < 1:
        raise ValueError("--unused-days must be an integer >= 1")
    if not isinstance(keep_db_backups, int) or isinstance(keep_db_backups, bool) or keep_db_backups < 0:
        raise ValueError("--keep-db-backups must be an integer >= 0")
    if (
        not isinstance(staging_grace_seconds, (int, float))
        or isinstance(staging_grace_seconds, bool)
        or not math.isfinite(staging_grace_seconds)
        or staging_grace_seconds < 0
    ):
        raise ValueError("staging_grace_seconds must be a finite number >= 0")

    clips_path = Path(config.CLIPS_DIR if clips_dir is None else clips_dir)
    raw_path = Path(config.RAW_CACHE_DIR if raw_cache_dir is None else raw_cache_dir)
    data_path = Path(config.DATA_DIR if data_dir is None else data_dir)
    charts_path = Path(config.CHARTS_DIR if charts_dir is None else charts_dir)
    songs_path = config.SONGS_CSV if songs_csv is None else Path(songs_csv)
    segments_path = Path(config.segment_cache_dir() if segment_cache_dir is None else segment_cache_dir)
    run_today = date.today() if today is None else today
    current_ts = time.time() if now_ts is None else float(now_ts)

    raw_resolved = raw_path.resolve()
    audio_cache_resolved = (clips_path / "audio").resolve()
    intermediates: list[CleanupItem] = []
    finals: list[CleanupItem] = []

    if clips_path.is_dir():
        for subdir in sorted(clips_path.iterdir()):
            if not subdir.is_dir():
                continue
            subdir_resolved = subdir.resolve()
            if subdir_resolved == raw_resolved or subdir_resolved == audio_cache_resolved:
                continue
            for entry in sorted(subdir.iterdir()):
                if (
                    entry.is_file()
                    and is_render_intermediate_name(entry.name)
                    and _is_older_than_grace(entry, current_ts, staging_grace_seconds)
                ):
                    intermediates.append(
                        CleanupItem(
                            category="intermediates",
                            path=entry,
                            size_bytes=_file_size(entry),
                            reason="render intermediate",
                        )
                    )
            final_path = subdir / "final_compilation.mp4"
            if final_path.is_file():
                finals.append(
                    CleanupItem(
                        category="finals",
                        path=final_path,
                        size_bytes=_file_size(final_path),
                        reason=(
                            "released compilation"
                            if include_finals
                            else "kept (pass --include-finals to delete)"
                        ),
                    )
                )

    protected = collect_protected_video_ids(charts_path, songs_path)
    raw_files_by_id: dict[str, list[Path]] = {}

    audio_cache_dir = clips_path / "audio"
    if audio_cache_dir.is_dir():
        for entry in sorted(audio_cache_dir.iterdir()):
            if not entry.is_file():
                continue
            if _is_audio_cache_intermediate(entry.name):
                if _is_older_than_grace(entry, current_ts, staging_grace_seconds):
                    intermediates.append(
                        CleanupItem(
                            category="intermediates",
                            path=entry,
                            size_bytes=_file_size(entry),
                            reason="leftover studio audio intermediate",
                        )
                    )
                continue
            vid = _studio_cache_video_id(entry.name)
            if vid:
                raw_files_by_id.setdefault(vid, []).append(entry)
                if entry.name.lower().startswith("studio_map_") and vid in protected:
                    mapped_audio_id = _studio_map_audio_id(entry)
                    if mapped_audio_id:
                        protected.add(mapped_audio_id)

    if raw_path.is_dir():
        for entry in sorted(raw_path.iterdir()):
            if not entry.is_file():
                continue
            if _is_raw_staging_or_part(entry.name):
                if _is_older_than_grace(entry, current_ts, staging_grace_seconds):
                    intermediates.append(
                        CleanupItem(
                            category="intermediates",
                            path=entry,
                            size_bytes=_file_size(entry),
                            reason="leftover staging or partial download",
                        )
                    )
                continue
            vid = _raw_cache_video_id(entry.name)
            if vid:
                raw_files_by_id.setdefault(vid, []).append(entry)

    usage = encoding.read_clip_usage(raw_path)

    unused_raw_clips: list[CleanupItem] = []
    untracked_raw_ids: list[str] = []
    untracked_raw_bytes = 0
    for vid in sorted(raw_files_by_id):
        if vid in protected:
            continue
        files = raw_files_by_id[vid]
        if vid not in usage:
            untracked_raw_ids.append(vid)
            untracked_raw_bytes += sum(_file_size(p) for p in files)
            continue
        age_days = (run_today - date.fromisoformat(usage[vid])).days
        if age_days >= unused_days:
            reason = f"unused for {age_days} days (last used {usage[vid]})"
            for entry in files:
                unused_raw_clips.append(
                    CleanupItem(
                        category="unused_raw_clips",
                        path=entry,
                        size_bytes=_file_size(entry),
                        video_id=vid,
                        reason=reason,
                    )
                )

    # A segment cache entry's last use is its .mp4 mtime (a cache hit touches it).
    unused_segments: list[CleanupItem] = []
    if segments_path.is_dir():
        for entry in sorted(segments_path.iterdir()):
            if not entry.is_file():
                continue
            if entry.name.endswith(".tmp"):
                if _is_older_than_grace(entry, current_ts, staging_grace_seconds):
                    intermediates.append(
                        CleanupItem(
                            category="intermediates",
                            path=entry,
                            size_bytes=_file_size(entry),
                            reason="leftover segment cache write",
                        )
                    )
                continue
            video = entry.with_suffix(".mp4")
            last_used = (video if video.is_file() else entry).stat().st_mtime
            age_days = int((current_ts - last_used) // 86400)
            if age_days >= unused_days:
                unused_segments.append(
                    CleanupItem(
                        category="unused_segments",
                        path=entry,
                        size_bytes=_file_size(entry),
                        reason=f"cached segment unused for {age_days} days",
                    )
                )

    db_backups: list[CleanupItem] = []
    if data_path.is_dir():
        backup_files = [p for p in data_path.glob("registry.*.pre-*.db") if p.is_file()]
        backup_files.sort(key=_db_backup_sort_key, reverse=True)
        for old_backup in backup_files[keep_db_backups:]:
            db_backups.append(
                CleanupItem(
                    category="db_backups",
                    path=old_backup,
                    size_bytes=_file_size(old_backup),
                    reason=f"older backup (keeping newest {keep_db_backups})",
                )
            )

    forbidden = (
        config.REPO_ROOT,
        config.DATA_DIR,
        config.ASSETS_DIR,
        clips_path,
        raw_path,
        data_path,
        charts_path,
        songs_path,
        segments_path,
    )
    temp_candidates = default_temp_dirs() if temp_dirs is None else list(temp_dirs)
    planned_temp_dirs: list[CleanupItem] = []
    seen_temp_dirs: set[Path] = set()
    for candidate in temp_candidates:
        resolved = _validate_temp_dir(candidate, forbidden)
        if resolved in seen_temp_dirs:
            continue
        seen_temp_dirs.add(resolved)
        if candidate.is_dir():
            planned_temp_dirs.append(
                CleanupItem(
                    category="temp_dirs",
                    path=candidate,
                    size_bytes=_dir_size(candidate),
                    is_dir=True,
                    reason="disposable temp check folder",
                )
            )

    return CleanupPlan(
        intermediates=intermediates,
        unused_raw_clips=unused_raw_clips,
        untracked_raw_ids=untracked_raw_ids,
        untracked_raw_bytes=untracked_raw_bytes,
        db_backups=db_backups,
        temp_dirs=planned_temp_dirs,
        finals=finals,
        include_finals=include_finals,
        unused_days=unused_days,
        keep_db_backups=keep_db_backups,
        protected_video_ids=protected,
        raw_cache_dir=raw_path,
        unused_segments=unused_segments,
    )


def _serialize_item(item: CleanupItem) -> dict:
    return {
        "category": item.category,
        "path": str(item.path),
        "size_bytes": item.size_bytes,
        "size_human": format_size(item.size_bytes),
        "is_dir": item.is_dir,
        "video_id": item.video_id,
        "reason": item.reason,
    }


def apply_cleanup(
    plan: CleanupPlan,
    *,
    dry_run: bool = True,
    seed_usage: bool = False,
    raw_cache_dir: Path | None = None,
    today: date | None = None,
) -> dict:
    run_today = date.today() if today is None else today
    resolved_raw_dir = (
        Path(raw_cache_dir)
        if raw_cache_dir is not None
        else (plan.raw_cache_dir if plan.raw_cache_dir is not None else config.RAW_CACHE_DIR)
    )

    deleted: list[dict] = []
    failed: list[dict] = []
    seeded_video_ids: list[str] = []
    removed_usage_ids: list[str] = []
    reclaimed_bytes = 0

    if dry_run and not seed_usage:
        mode = "dry_run"
    elif dry_run and seed_usage:
        mode = "seed_only"
        if plan.untracked_raw_ids:
            try:
                encoding.record_clip_usage(
                    plan.untracked_raw_ids,
                    used_date=run_today,
                    raw_cache_dir=resolved_raw_dir,
                )
                seeded_video_ids = list(plan.untracked_raw_ids)
            except OSError as err:
                failed.append({"path": str(encoding.clip_usage_path(resolved_raw_dir)), "error": str(err)})
    else:
        mode = "apply"
        if plan.untracked_raw_ids:
            try:
                encoding.record_clip_usage(
                    plan.untracked_raw_ids,
                    used_date=run_today,
                    raw_cache_dir=resolved_raw_dir,
                )
                seeded_video_ids = list(plan.untracked_raw_ids)
            except OSError as err:
                failed.append({"path": str(encoding.clip_usage_path(resolved_raw_dir)), "error": str(err)})

        planned_unused_counts: dict[str, int] = {}
        for item in plan.unused_raw_clips:
            if item.video_id:
                planned_unused_counts[item.video_id] = planned_unused_counts.get(item.video_id, 0) + 1
        deleted_unused_counts: dict[str, int] = {}

        for item in plan.deletion_items:
            try:
                if item.is_dir:
                    shutil.rmtree(item.path)
                else:
                    item.path.unlink()
            except OSError as err:
                failed.append({"path": str(item.path), "error": str(err)})
                continue
            deleted.append(_serialize_item(item))
            reclaimed_bytes += item.size_bytes
            if item.category == "unused_raw_clips" and item.video_id:
                deleted_unused_counts[item.video_id] = deleted_unused_counts.get(item.video_id, 0) + 1

        fully_deleted_ids = [
            vid for vid, count in sorted(planned_unused_counts.items())
            if deleted_unused_counts.get(vid, 0) == count
        ]
        if fully_deleted_ids:
            try:
                encoding.remove_clip_usage_entries(fully_deleted_ids, raw_cache_dir=resolved_raw_dir)
                removed_usage_ids = fully_deleted_ids
            except OSError as err:
                failed.append({"path": str(encoding.clip_usage_path(resolved_raw_dir)), "error": str(err)})

    return {
        "mode": mode,
        "include_finals": plan.include_finals,
        "unused_days": plan.unused_days,
        "keep_db_backups": plan.keep_db_backups,
        "protected_video_count": len(plan.protected_video_ids),
        "untracked_raw_ids": list(plan.untracked_raw_ids),
        "untracked_raw_bytes": plan.untracked_raw_bytes,
        "total_delete_bytes": plan.total_delete_bytes,
        "reclaimed_bytes": reclaimed_bytes,
        "seeded_video_ids": seeded_video_ids,
        "removed_usage_ids": removed_usage_ids,
        "categories": {
            "intermediates": [_serialize_item(i) for i in plan.intermediates],
            "unused_raw_clips": [_serialize_item(i) for i in plan.unused_raw_clips],
            "unused_segments": [_serialize_item(i) for i in plan.unused_segments],
            "db_backups": [_serialize_item(i) for i in plan.db_backups],
            "temp_dirs": [_serialize_item(i) for i in plan.temp_dirs],
            "finals": [_serialize_item(i) for i in plan.finals],
        },
        "deleted": deleted,
        "failed": failed,
    }


def _append_section(lines: list[str], title: str, items: list[CleanupItem]) -> None:
    subtotal = sum(item.size_bytes for item in items)
    lines.append(f"[{title}] {len(items)} item(s) - {format_size(subtotal)} ({subtotal} bytes)")
    if not items:
        lines.append("  (none)")
        return
    for item in items:
        suffix = f" - {item.reason}" if item.reason else ""
        lines.append(f"  - {item.path} ({format_size(item.size_bytes)}, {item.size_bytes} bytes){suffix}")


def format_plan_report(plan: CleanupPlan, result: dict | None = None) -> str:
    mode = "dry_run" if result is None else result.get("mode", "dry_run")
    lines: list[str] = []

    if mode == "dry_run":
        lines.append("DRY RUN - no files were deleted. Pass --apply to delete.")
    elif mode == "seed_only":
        lines.append("DRY RUN (seed-usage only) - no files were deleted. Pass --apply to delete.")
    else:
        lines.append("APPLY - cleanup executed.")
    lines.append("")

    _append_section(lines, "intermediates", plan.intermediates)
    lines.append("")

    _append_section(lines, "unused_raw_clips", plan.unused_raw_clips)
    if plan.untracked_raw_ids:
        lines.append(
            f"  untracked -> seed today: {len(plan.untracked_raw_ids)} clip(s) "
            f"({format_size(plan.untracked_raw_bytes)}, {plan.untracked_raw_bytes} bytes): "
            f"{', '.join(plan.untracked_raw_ids)}"
        )
    lines.append("")

    _append_section(lines, "unused_segments", plan.unused_segments)
    lines.append("")

    _append_section(lines, "db_backups", plan.db_backups)
    lines.append("")

    _append_section(lines, "temp_dirs", plan.temp_dirs)
    lines.append("")

    finals_label = (
        "finals (scheduled for deletion)"
        if plan.include_finals
        else "finals (informational only - kept unless --include-finals)"
    )
    _append_section(lines, finals_label, plan.finals)
    lines.append("")

    total_delete = plan.total_delete_bytes
    lines.append(
        f"Total scheduled for deletion: {len(plan.deletion_items)} item(s) - "
        f"{format_size(total_delete)} ({total_delete} bytes)"
    )
    if result is not None and mode == "seed_only":
        seeded = result.get("seeded_video_ids", [])
        lines.append(f"Seeded clip usage entries: {len(seeded)}")
    elif result is not None and mode == "apply":
        reclaimed = result.get("reclaimed_bytes", 0)
        lines.append(
            f"Deleted: {len(result.get('deleted', []))} item(s) - "
            f"{format_size(reclaimed)} ({reclaimed} bytes)"
        )
        seeded = result.get("seeded_video_ids", [])
        if seeded:
            lines.append(f"Seeded clip usage entries: {len(seeded)}")
        failures = result.get("failed", [])
        if failures:
            lines.append(f"Failed: {len(failures)} item(s)")
            for failure in failures:
                lines.append(f"  - {failure['path']}: {failure['error']}")

    return "\n".join(lines)
