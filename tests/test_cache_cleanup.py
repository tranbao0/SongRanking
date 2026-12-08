"""
Offline tests for clip usage tracking, cache cleanup planning/execution,
and the `run.py clean-cache` CLI.
"""

import io
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401  (puts src/ on sys.path)

import run
from render import encoding
from shared import cache_cleanup, config


class ClipUsageTrackingTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw_dir = self.root / "raw"
        self.raw_dir.mkdir()
        self.enterContext(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))

    def test_record_and_read_clip_usage_preserves_existing_keys(self):
        first = encoding.record_clip_usage(["vid00000001", "vid00000002"], used_date=date(2026, 10, 1))
        self.assertEqual(first, {"vid00000001": "2026-10-01", "vid00000002": "2026-10-01"})

        second = encoding.record_clip_usage(["vid00000002", "vid00000003"], used_date="2026-11-15")
        self.assertEqual(
            second,
            {
                "vid00000001": "2026-10-01",
                "vid00000002": "2026-11-15",
                "vid00000003": "2026-11-15",
            },
        )
        self.assertEqual(encoding.read_clip_usage(), second)
        self.assertEqual(
            set(self.raw_dir.iterdir()),
            {encoding.clip_usage_path(), self.raw_dir / config.CLIP_USAGE_LOCK_FILENAME},
        )

    def test_read_clip_usage_handles_missing_corrupt_and_invalid_entries(self):
        self.assertEqual(encoding.read_clip_usage(), {})

        usage_file = encoding.clip_usage_path()
        usage_file.write_text("{not valid json", encoding="utf-8")
        self.assertEqual(encoding.read_clip_usage(), {})

        usage_file.write_text('["not", "a", "dict"]', encoding="utf-8")
        self.assertEqual(encoding.read_clip_usage(), {})

        usage_file.write_text(
            json.dumps(
                {
                    "valid000001": "2026-12-01",
                    "": "2026-12-01",
                    "bad_date": "not-a-date",
                    "compact_date": "20261201",
                    "non_str_val": 20261201,
                }
            ),
            encoding="utf-8",
        )
        self.assertEqual(encoding.read_clip_usage(), {"valid000001": "2026-12-01"})

    def test_remove_clip_usage_entries_removes_only_requested_keys(self):
        self.assertEqual(encoding.remove_clip_usage_entries(["missing0001"]), {})
        self.assertFalse(encoding.clip_usage_path().exists())

        encoding.record_clip_usage(["vid00000001", "vid00000002"], used_date="2026-10-01")
        updated = encoding.remove_clip_usage_entries(["vid00000001", "missing0001"])
        self.assertEqual(updated, {"vid00000002": "2026-10-01"})
        self.assertEqual(encoding.read_clip_usage(), {"vid00000002": "2026-10-01"})

    def test_video_id_for_clip_handles_urls_height_named_and_legacy_paths(self):
        self.assertEqual(
            encoding.video_id_for_clip("https://www.youtube.com/watch?v=0JQ9k6kcKVs"),
            "0JQ9k6kcKVs",
        )
        self.assertEqual(
            encoding.video_id_for_clip("https://youtu.be/0JQ9k6kcKVs"),
            "0JQ9k6kcKVs",
        )
        self.assertEqual(
            encoding.video_id_for_clip("/tmp/raw/0JQ9k6kcKVs_2160p.mp4"),
            "0JQ9k6kcKVs",
        )
        self.assertEqual(
            encoding.video_id_for_clip("/tmp/raw/0JQ9k6kcKVs.mp4"),
            "0JQ9k6kcKVs",
        )
        self.assertEqual(
            encoding.video_id_for_clip("/tmp/raw/0JQ9k6kcKVs.download.tmp.mp4"),
            "0JQ9k6kcKVs",
        )

    def test_concurrent_record_clip_usage_preserves_all_updates(self):
        real_read = encoding.read_clip_usage

        def delayed_read(*args, **kwargs):
            data = real_read(*args, **kwargs)
            time.sleep(0.02)
            return data

        barrier = threading.Barrier(4)
        errors: list[Exception] = []

        def worker(index: int):
            try:
                barrier.wait()
                encoding.record_clip_usage([f"conc000000{index}"], used_date="2026-12-05")
            except Exception as err:
                errors.append(err)

        with mock.patch.object(encoding, "read_clip_usage", side_effect=delayed_read):
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        self.assertEqual(errors, [])
        self.assertEqual(
            encoding.read_clip_usage(),
            {f"conc000000{i}": "2026-12-05" for i in range(4)},
        )


class ProtectedVideoIdsTest(unittest.TestCase):
    def test_collect_protected_video_ids_reads_all_chart_csvs_including_unranked_and_songs_csv(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        charts_dir = root / "charts"
        charts_dir.mkdir()
        (charts_dir / "kpop_alltime.csv").write_text(
            "rank,title,url\n"
            "1,Ranked Song,https://www.youtube.com/watch?v=ranked00001\n"
            ",Fallback Song,https://youtu.be/unrank00002\n"
            "2,Bad URL,not-a-url\n",
            encoding="utf-8",
        )
        (charts_dir / "kpop_new_week.csv").write_text(
            "rank,title,url\n"
            "1,Weekly Song,https://www.youtube.com/watch?v=weekly00003\n",
            encoding="utf-8",
        )
        songs_csv = root / "songs.csv"
        songs_csv.write_text(
            "rank,title,url\n"
            "1,Manual Song,https://www.youtube.com/watch?v=manual00004\n",
            encoding="utf-8",
        )

        protected = cache_cleanup.collect_protected_video_ids(charts_dir, songs_csv)
        self.assertEqual(
            protected,
            {"ranked00001", "unrank00002", "weekly00003", "manual00004"},
        )


class CacheCleanupPlanAndApplyTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clips_dir = self.root / "assets" / "clips"
        self.raw_dir = self.clips_dir / "raw"
        self.data_dir = self.root / "data"
        self.charts_dir = self.data_dir / "charts"
        self.songs_csv = self.data_dir / "songs.csv"
        self.raw_dir.mkdir(parents=True)
        self.charts_dir.mkdir(parents=True)
        self.today = date(2026, 12, 5)

    def _plan(self, **kwargs):
        defaults = dict(
            clips_dir=self.clips_dir,
            raw_cache_dir=self.raw_dir,
            data_dir=self.data_dir,
            charts_dir=self.charts_dir,
            songs_csv=self.songs_csv,
            temp_dirs=[],
            today=self.today,
        )
        defaults.update(kwargs)
        return cache_cleanup.plan_cleanup(**defaults)

    def test_intermediates_sweeps_segments_transitions_and_raw_staging_only(self):
        chart_dir = self.clips_dir / "kpop_alltime"
        chart_dir.mkdir()
        seg = chart_dir / "seg_1_song.mp4"
        trans = chart_dir / "trans_2_1.mp4"
        seg_upper = chart_dir / "SEG_3.MP4"
        final = chart_dir / "final_compilation.mp4"
        thumb = chart_dir / "thumbnail.jpg"
        other = chart_dir / "notes.txt"
        old_ts = time.time() - 7200
        for p, data in [
            (seg, b"a" * 100),
            (trans, b"b" * 200),
            (seg_upper, b"c" * 50),
            (final, b"f" * 500),
            (thumb, b"t" * 120),
            (other, b"x" * 20),
        ]:
            p.write_bytes(data)
            os.utime(p, (old_ts, old_ts))

        raw_final = self.raw_dir / "keepraw0001_1080p.mp4"
        raw_window = self.raw_dir / "keepraw0001.window"
        dl_tmp = self.raw_dir / "vid1.download.tmp.mp4"
        up_part = self.raw_dir / "vid2.upgrade.tmp.mp4.part"
        shift_tmp = self.raw_dir / "vid3.shift.tmp.mp4"
        plain_part = self.raw_dir / "vid4.mp4.part"
        for p in (raw_final, raw_window, dl_tmp, up_part, shift_tmp, plain_part):
            p.write_bytes(b"1234567890")
            os.utime(p, (old_ts, old_ts))
        encoding.record_clip_usage(["keepraw0001"], used_date=self.today, raw_cache_dir=self.raw_dir)

        plan = self._plan()
        planned_paths = {item.path for item in plan.intermediates}
        self.assertEqual(planned_paths, {seg, trans, seg_upper, dl_tmp, up_part, shift_tmp, plain_part})

        dry_res = cache_cleanup.apply_cleanup(plan, dry_run=True, raw_cache_dir=self.raw_dir, today=self.today)
        self.assertEqual(dry_res["mode"], "dry_run")
        self.assertEqual(dry_res["deleted"], [])
        for p in planned_paths:
            self.assertTrue(p.exists())

        apply_res = cache_cleanup.apply_cleanup(plan, dry_run=False, raw_cache_dir=self.raw_dir, today=self.today)
        self.assertEqual(apply_res["mode"], "apply")
        self.assertEqual(apply_res["failed"], [])
        for p in planned_paths:
            self.assertFalse(p.exists())
        for kept in (final, thumb, other, raw_final, raw_window):
            self.assertTrue(kept.exists())

    def test_audio_cache_dir_is_never_swept(self):
        old_ts = time.time() - 7200
        for folder in ("audio", "kpop_alltime"):
            (self.clips_dir / folder).mkdir()
            for name in ("outro_bg.mp4", "outro_bg.m4a", "outro_bg.m4a.meta.json"):
                path = self.clips_dir / folder / name
                path.write_bytes(b"cached")
                os.utime(path, (old_ts, old_ts))

        scheduled = {item.path.resolve() for item in self._plan(include_finals=True).deletion_items}
        audio_files = {path.resolve() for path in (self.clips_dir / "audio").iterdir()}
        self.assertEqual(scheduled & audio_files, set())
        self.assertIn((self.clips_dir / "kpop_alltime" / "outro_bg.mp4").resolve(), scheduled)

    def test_untracked_legacy_raw_clip_never_deleted_and_seeded_on_seed_or_apply(self):
        legacy = self.raw_dir / "legacy00001.mp4"
        sidecar = self.raw_dir / "legacy00001.window"
        legacy.write_bytes(b"x" * 300)
        sidecar.write_text("10\n25\n", encoding="utf-8")
        old_ts = 1_500_000_000
        os.utime(legacy, (old_ts, old_ts))

        plan = self._plan()
        self.assertEqual(plan.unused_raw_clips, [])
        self.assertEqual(plan.untracked_raw_ids, ["legacy00001"])
        self.assertEqual(plan.untracked_raw_bytes, legacy.stat().st_size + sidecar.stat().st_size)

        report = cache_cleanup.format_plan_report(plan)
        self.assertIn("DRY RUN - no files were deleted. Pass --apply to delete.", report)
        self.assertIn("untracked -> seed today", report)

        usage_file = encoding.clip_usage_path(self.raw_dir)
        cache_cleanup.apply_cleanup(plan, dry_run=True, raw_cache_dir=self.raw_dir, today=self.today)
        self.assertFalse(usage_file.exists())

        seed_res = cache_cleanup.apply_cleanup(
            plan, dry_run=True, seed_usage=True, raw_cache_dir=self.raw_dir, today=self.today,
        )
        self.assertEqual(seed_res["seeded_video_ids"], ["legacy00001"])
        self.assertEqual(seed_res["deleted"], [])
        self.assertTrue(legacy.exists())
        self.assertEqual(encoding.read_clip_usage(self.raw_dir), {"legacy00001": "2026-12-05"})

        # Reset usage file and verify --apply also seeds without deleting the legacy clip.
        usage_file.unlink()
        plan2 = self._plan()
        apply_res = cache_cleanup.apply_cleanup(
            plan2, dry_run=False, raw_cache_dir=self.raw_dir, today=self.today,
        )
        self.assertEqual(apply_res["seeded_video_ids"], ["legacy00001"])
        self.assertTrue(legacy.exists())
        self.assertTrue(sidecar.exists())
        self.assertEqual(encoding.read_clip_usage(self.raw_dir), {"legacy00001": "2026-12-05"})

    def test_unused_raw_clip_pruned_at_threshold_with_all_variants_and_sidecars(self):
        # 64 days old -> keep; 65 days old -> prune; 120 days old in CSV -> protect.
        (self.charts_dir / "kpop_alltime.csv").write_text(
            "rank,title,url\n"
            ",Protected Chart Fallback,https://www.youtube.com/watch?v=protchart01\n",
            encoding="utf-8",
        )
        self.songs_csv.write_text(
            "rank,title,url\n"
            "1,Protected Songs Entry,https://www.youtube.com/watch?v=protsongs01\n",
            encoding="utf-8",
        )

        keep_64 = self.raw_dir / "keep6400001_1080p.mp4"
        keep_64.write_bytes(b"k" * 100)

        prune_files = [
            self.raw_dir / "prune650001_1080p.mp4",
            self.raw_dir / "prune650001.mp4",
            self.raw_dir / "prune650001.window",
            self.raw_dir / "prune650001.mp4.window",
            self.raw_dir / "prune650001_1080p.mp4.window",
            self.raw_dir / "prune650001.quality.json",
        ]
        for p in prune_files:
            p.write_bytes(b"p" * 40)

        prot_chart = self.raw_dir / "protchart01_2160p.mp4"
        prot_songs = self.raw_dir / "protsongs01_1440p.mp4"
        prot_chart.write_bytes(b"c" * 80)
        prot_songs.write_bytes(b"s" * 80)

        encoding.record_clip_usage(["keep6400001"], used_date=date(2026, 10, 2), raw_cache_dir=self.raw_dir)
        encoding.record_clip_usage(["prune650001"], used_date=date(2026, 10, 1), raw_cache_dir=self.raw_dir)
        encoding.record_clip_usage(
            ["protchart01", "protsongs01"], used_date=date(2026, 8, 7), raw_cache_dir=self.raw_dir,
        )

        plan = self._plan(unused_days=65)
        self.assertEqual({item.path for item in plan.unused_raw_clips}, set(prune_files))
        self.assertEqual(plan.untracked_raw_ids, [])

        result = cache_cleanup.apply_cleanup(plan, dry_run=False, raw_cache_dir=self.raw_dir, today=self.today)
        self.assertEqual(result["failed"], [])
        for p in prune_files:
            self.assertFalse(p.exists())
        for kept in (keep_64, prot_chart, prot_songs):
            self.assertTrue(kept.exists())
        remaining_usage = encoding.read_clip_usage(self.raw_dir)
        self.assertNotIn("prune650001", remaining_usage)
        self.assertIn("keep6400001", remaining_usage)
        self.assertIn("protchart01", remaining_usage)
        self.assertIn("protsongs01", remaining_usage)

    def test_db_backups_keeps_newest_two_across_all_pre_backup_types(self):
        working = self.data_dir / ".registry_working.db"
        working.write_bytes(b"working")
        names = [
            "registry.20261201-010000.pre-pull.db",
            "registry.20261202-010000.pre-clean-db.db",
            "registry.20261203-010000.pre-merge-versions.db",
            "registry.20261204-010000.pre-manual-pass.db",
            "registry.20261205-010000-123456.pre-pull.db",
        ]
        paths = []
        for name in names:
            p = self.data_dir / name
            p.write_bytes(b"backup" * 10)
            paths.append(p)

        plan = self._plan(keep_db_backups=2)
        self.assertEqual({item.path for item in plan.db_backups}, set(paths[:3]))

        cache_cleanup.apply_cleanup(plan, dry_run=False, raw_cache_dir=self.raw_dir, today=self.today)
        self.assertTrue(working.exists())
        for kept in paths[3:]:
            self.assertTrue(kept.exists())
        for deleted in paths[:3]:
            self.assertFalse(deleted.exists())

    def test_temp_dirs_scans_recursive_size_deletes_on_apply_and_rejects_dangerous_paths(self):
        temp_dir = self.root / "top20check"
        nested = temp_dir / "sub"
        nested.mkdir(parents=True)
        (temp_dir / "a.bin").write_bytes(b"1" * 120)
        (nested / "b.bin").write_bytes(b"2" * 80)

        plan = self._plan(temp_dirs=[temp_dir])
        self.assertEqual(len(plan.temp_dirs), 1)
        self.assertEqual(plan.temp_dirs[0].size_bytes, 200)
        self.assertTrue(plan.temp_dirs[0].is_dir)

        cache_cleanup.apply_cleanup(plan, dry_run=False, raw_cache_dir=self.raw_dir, today=self.today)
        self.assertFalse(temp_dir.exists())

        for dangerous in (
            Path(self.root.anchor),
            Path.home(),
            config.REPO_ROOT,
            self.data_dir,
            config.ASSETS_DIR,
            self.root,
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {dangerous}"):
                self._plan(temp_dirs=[dangerous])

    def test_temp_dir_rejects_descendants_of_protected_directories(self):
        chart_dir = self.clips_dir / "kpop_alltime"
        chart_dir.mkdir(parents=True)
        final = chart_dir / "final_compilation.mp4"
        thumb = chart_dir / "thumbnail.jpg"
        chart_csv = self.charts_dir / "kpop_alltime.csv"
        final.write_bytes(b"final")
        thumb.write_bytes(b"thumb")
        chart_csv.write_text("rank,title,url\n1,S,https://www.youtube.com/watch?v=abc00000001\n", encoding="utf-8")
        self.songs_csv.write_text("rank,title,url\n", encoding="utf-8")

        for protected_descendant in (
            chart_dir,
            self.charts_dir,
            self.raw_dir / "nested",
            self.songs_csv,
            config.ASSETS_DIR / "clips" / "kpop_alltime",
            config.DATA_DIR / "charts",
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {protected_descendant}"):
                self._plan(temp_dirs=[protected_descendant])

        self.assertTrue(final.exists())
        self.assertTrue(thumb.exists())
        self.assertTrue(chart_csv.exists())

    def test_fresh_staging_and_intermediate_files_within_grace_window_are_skipped(self):
        now_ts = 1_800_000_000.0
        fresh_ts = now_ts - 60.0
        stale_ts = now_ts - 7200.0

        chart_dir = self.clips_dir / "kpop_alltime"
        chart_dir.mkdir()
        fresh_seg = chart_dir / "seg_1_active.mp4"
        fresh_trans = chart_dir / "trans_2_1_active.mp4"
        stale_seg = chart_dir / "seg_9_stale.mp4"
        fresh_dl = self.raw_dir / "active00001.download.tmp.mp4"
        fresh_part = self.raw_dir / "active00002.upgrade.tmp.mp4.part"
        stale_dl = self.raw_dir / "stale000001.download.tmp.mp4"
        lock_file = self.raw_dir / ".clip_usage.lock"

        for p in (fresh_seg, fresh_trans, fresh_dl, fresh_part, lock_file):
            p.write_bytes(b"active")
            os.utime(p, (fresh_ts, fresh_ts))
        for p in (stale_seg, stale_dl):
            p.write_bytes(b"stale")
            os.utime(p, (stale_ts, stale_ts))

        plan = self._plan(now_ts=now_ts)
        planned_paths = {item.path for item in plan.intermediates}
        self.assertEqual(planned_paths, {stale_seg, stale_dl})
        self.assertEqual(plan.untracked_raw_ids, [])

        cache_cleanup.apply_cleanup(plan, dry_run=False, raw_cache_dir=self.raw_dir, today=self.today)
        for kept in (fresh_seg, fresh_trans, fresh_dl, fresh_part, lock_file):
            self.assertTrue(kept.exists())
        for removed in (stale_seg, stale_dl):
            self.assertFalse(removed.exists())

        for bad_grace in (-1.0, True):
            with self.assertRaises(ValueError):
                self._plan(staging_grace_seconds=bad_grace, now_ts=now_ts)

    def test_finals_kept_by_default_and_deleted_only_with_include_finals_leaving_thumbnail_intact(self):
        chart_dir = self.clips_dir / "kpop_new_week"
        chart_dir.mkdir()
        final = chart_dir / "final_compilation.mp4"
        thumb = chart_dir / "thumbnail.jpg"
        final.write_bytes(b"v" * 1024)
        thumb.write_bytes(b"j" * 256)

        plan_default = self._plan(include_finals=False)
        self.assertEqual([item.path for item in plan_default.finals], [final])
        self.assertEqual(plan_default.deletion_items, [])
        cache_cleanup.apply_cleanup(plan_default, dry_run=False, raw_cache_dir=self.raw_dir, today=self.today)
        self.assertTrue(final.exists())
        self.assertTrue(thumb.exists())

        plan_finals = self._plan(include_finals=True)
        self.assertEqual([item.path for item in plan_finals.deletion_items], [final])
        cache_cleanup.apply_cleanup(plan_finals, dry_run=False, raw_cache_dir=self.raw_dir, today=self.today)
        self.assertFalse(final.exists())
        self.assertTrue(thumb.exists())

    def test_plan_cleanup_validates_numeric_options(self):
        for bad_days in (0, -5, True):
            with self.assertRaises(ValueError):
                self._plan(unused_days=bad_days)
        for bad_keep in (-1, False):
            with self.assertRaises(ValueError):
                self._plan(keep_db_backups=bad_keep)


class CleanCacheCliTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clips_dir = self.root / "assets" / "clips"
        self.raw_dir = self.clips_dir / "raw"
        self.data_dir = self.root / "data"
        self.charts_dir = self.data_dir / "charts"
        self.songs_csv = self.data_dir / "songs.csv"
        self.raw_dir.mkdir(parents=True)
        self.charts_dir.mkdir(parents=True)

        self.chart_dir = self.clips_dir / "kpop_alltime"
        self.chart_dir.mkdir()
        self.seg = self.chart_dir / "seg_1.mp4"
        self.final = self.chart_dir / "final_compilation.mp4"
        self.thumb = self.chart_dir / "thumbnail.jpg"
        self.seg.write_bytes(b"s" * 100)
        old_ts = time.time() - 7200
        os.utime(self.seg, (old_ts, old_ts))
        self.final.write_bytes(b"f" * 500)
        self.thumb.write_bytes(b"t" * 80)

        self.untracked = self.raw_dir / "untrack0001_1080p.mp4"
        self.untracked.write_bytes(b"u" * 200)

        self.enterContext(mock.patch.object(config, "CLIPS_DIR", self.clips_dir))
        self.enterContext(mock.patch.object(config, "RAW_CACHE_DIR", self.raw_dir))
        self.enterContext(mock.patch.object(config, "DATA_DIR", self.data_dir))
        self.enterContext(mock.patch.object(config, "CHARTS_DIR", self.charts_dir))
        self.enterContext(mock.patch.object(config, "SONGS_CSV", self.songs_csv))
        self.enterContext(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
        self.enterContext(mock.patch.object(cache_cleanup, "default_temp_dirs", return_value=[]))
        self.enterContext(mock.patch.object(run.config, "load_env"))
        self.enterContext(mock.patch.object(run.config, "configure_console"))
        self.ytdlp_check = self.enterContext(mock.patch.object(run, "ensure_yt_dlp_up_to_date"))

    def _run_cli(self, *args: str) -> str:
        with mock.patch("sys.argv", ["run.py", *args]), redirect_stdout(io.StringIO()) as out:
            run.main()
        return out.getvalue()

    def test_default_cli_is_strictly_dry_run_and_offline(self):
        output = self._run_cli("clean-cache")
        self.ytdlp_check.assert_not_called()
        self.assertIn("DRY RUN - no files were deleted. Pass --apply to delete.", output)
        self.assertIn("untracked -> seed today", output)
        self.assertTrue(self.seg.exists())
        self.assertTrue(self.final.exists())
        self.assertFalse(encoding.clip_usage_path(self.raw_dir).exists())

    def test_cli_json_outputs_valid_structure(self):
        output = self._run_cli("clean-cache", "--json")
        self.ytdlp_check.assert_not_called()
        payload = json.loads(output)
        self.assertEqual(payload["mode"], "dry_run")
        self.assertEqual(payload["untracked_raw_ids"], ["untrack0001"])
        self.assertEqual(
            [item["path"] for item in payload["categories"]["intermediates"]],
            [str(self.seg)],
        )
        self.assertEqual(
            [item["path"] for item in payload["categories"]["finals"]],
            [str(self.final)],
        )

    def test_cli_rejects_invalid_flag_combinations_and_values(self):
        for bad_args in (
            ("clean-cache", "--unused-days", "0"),
            ("clean-cache", "--keep-db-backups", "-1"),
            ("clean-cache", "--dry-run", "--seed-usage"),
            ("clean-cache", "--dry-run", "--apply"),
        ):
            with mock.patch("sys.argv", ["run.py", *bad_args]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    run.main()
            self.assertEqual(ctx.exception.code, 2)

    def test_cli_seed_usage_only_seeds_without_deleting(self):
        self._run_cli("clean-cache", "--seed-usage")
        self.assertTrue(self.seg.exists())
        self.assertTrue(self.final.exists())
        self.assertIn("untrack0001", encoding.read_clip_usage(self.raw_dir))

    def test_cli_apply_deletes_planned_and_respects_include_finals(self):
        self._run_cli("clean-cache", "--apply")
        self.assertFalse(self.seg.exists())
        self.assertTrue(self.final.exists())
        self.assertTrue(self.thumb.exists())
        self.assertTrue(self.untracked.exists())
        self.assertIn("untrack0001", encoding.read_clip_usage(self.raw_dir))

        self._run_cli("clean-cache", "--apply", "--include-finals")
        self.assertFalse(self.final.exists())
        self.assertTrue(self.thumb.exists())

    def test_cli_rejects_protected_descendant_temp_dir(self):
        chart_csv = self.charts_dir / "kpop_alltime.csv"
        chart_csv.write_text("rank,title,url\n1,S,https://www.youtube.com/watch?v=abc00000001\n", encoding="utf-8")

        with mock.patch(
            "sys.argv",
            [
                "run.py",
                "clean-cache",
                "--apply",
                "--temp-dir",
                str(self.chart_dir),
                "--temp-dir",
                str(self.charts_dir),
            ],
        ), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                run.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertTrue(self.final.exists())
        self.assertTrue(self.thumb.exists())
        self.assertTrue(chart_csv.exists())


if __name__ == "__main__":
    unittest.main()
