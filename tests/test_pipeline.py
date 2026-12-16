import contextlib
import csv
import io
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401
from render import encoding, heatmap, pipeline
from shared import render_meta
from tests.test_song_section import _tone_segment, _write_mp4_from_samples


def _write_truncated_audio_mp4(out_path, video_s=15.0, audio_s=13.8):
    wav_path = f"{out_path}.wav"
    samples = _tone_segment(audio_s, -10.0)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(samples.tobytes())
    try:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"color=c=black:s=64x64:r=10:d={video_s:.2f}",
                "-i", wav_path,
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "96k", out_path,
            ],
            check=True,
        )
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)
    return out_path


_HAS_FFMPEG = shutil.which("ffmpeg") is not None


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg is required for pipeline cache validation tests")
class PipelineCachedClipValidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw_dir = self.root / "raw"
        self.raw_dir.mkdir()
        self.clips_dir = self.root / "clips"
        self.clips_dir.mkdir()
        self.csv_path = self.root / "songs.csv"

    def _write_csv(self, rows):
        fieldnames = [
            "rank", "title", "artist", "url", "peak", "is_new_entry",
            "start", "end", "years_on_chart", "release_date",
            "last_views", "last_rank", "views_baseline", "views_baseline_at",
        ]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

    def _run_offline_csv(self, pick_return=(75.0, 90.0)):
        encode_calls = []
        transition_calls = []
        download_calls = []
        saved_songs = []

        def fake_download(rank, url, start, end, min_height=None):
            download_calls.append((rank, url, start, end))
            return f"fresh_{rank}.mp4"

        def fake_encode(style, raw_clip, **kwargs):
            encode_calls.append((raw_clip, kwargs))
            return f"seg_{kwargs['rank']}.mp4"

        def fake_transition(*args, **kwargs):
            transition_calls.append((args, kwargs))
            return "trans.mp4"

        def capture_save(songs, *args, **kwargs):
            saved_songs.extend(dict(s) for s in songs)

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
            pick_mock = stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=pick_return))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", side_effect=fake_transition))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state", side_effect=capture_save))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        return pick_mock, download_calls, encode_calls, transition_calls, saved_songs

    def test_reuses_and_caps_valid_20s_cached_clip_and_repicks_invalid_outro_clip(self):
        good_id = "good1234567"
        bad_id = "bad12345678"

        good_raw = _write_mp4_from_samples(
            _tone_segment(20.0, -10.0),
            str(self.raw_dir / f"{good_id}_1080p.mp4"),
        )
        bad_raw = _write_mp4_from_samples(
            _tone_segment(20.0, -25.0),
            str(self.raw_dir / f"{bad_id}_1080p.mp4"),
        )
        self.addCleanup(encoding._forget_duration, good_raw)
        self.addCleanup(encoding._forget_duration, bad_raw)

        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            encoding.write_raw_window(good_raw, "60.00", "80.00")
            encoding.write_raw_window(bad_raw, "176.00", "196.00")

        self._write_csv([
            {
                "rank": "1", "title": "Good Song", "artist": "Artist A",
                "url": f"https://www.youtube.com/watch?v={good_id}",
                "peak": "", "is_new_entry": "false",
                "start": "60.00", "end": "80.00",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "200000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
            {
                "rank": "2", "title": "Quiet Outro", "artist": "Artist B",
                "url": f"https://www.youtube.com/watch?v={bad_id}",
                "peak": "", "is_new_entry": "false",
                "start": "176.00", "end": "196.00",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "100000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        pick_mock, download_calls, encode_calls, transition_calls, saved_rows = self._run_offline_csv(
            pick_return=(82.0, 97.0),
        )

        # Good clip is reused with zero downloads and capped to 60.00..75.00.
        # Bad clip fails song-section validation, re-picks, and re-downloads.
        pick_mock.assert_called_once_with(
            f"https://www.youtube.com/watch?v={bad_id}",
            extra_excluded=[(176.0, 196.0)],
        )
        self.assertEqual(len(download_calls), 1)
        self.assertEqual(download_calls[0][1], f"https://www.youtube.com/watch?v={bad_id}")
        self.assertEqual(download_calls[0][2], "82.00")
        self.assertEqual(download_calls[0][3], "97.00")

        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            self.assertEqual(encoding.read_raw_window(good_raw), ("60.00", "75.00"))

        by_title = {r["title"]: r for r in saved_rows}
        self.assertEqual((by_title["Good Song"]["start"], by_title["Good Song"]["end"]), ("60.00", "75.00"))
        self.assertEqual((by_title["Quiet Outro"]["start"], by_title["Quiet Outro"]["end"]), ("82.00", "97.00"))

        # Pipeline passes CLIP_DURATION cap to encode_song and encode_transition.
        self.assertTrue(encode_calls)
        for _, kw in encode_calls:
            self.assertEqual(kw.get("max_duration"), heatmap.CLIP_DURATION)
        self.assertEqual(len(transition_calls), 1)
        self.assertEqual(transition_calls[0][1].get("max_duration"), heatmap.CLIP_DURATION)

    def test_default_window_cache_hit_validates_and_caps_sidecar_window(self):
        good_id = "defg1234567"
        bad_id = "defb1234567"

        good_raw = _write_mp4_from_samples(
            _tone_segment(20.0, -10.0),
            str(self.raw_dir / f"{good_id}_1080p.mp4"),
        )
        bad_raw = _write_mp4_from_samples(
            _tone_segment(20.0, -25.0),
            str(self.raw_dir / f"{bad_id}_1080p.mp4"),
        )
        self.addCleanup(encoding._forget_duration, good_raw)
        self.addCleanup(encoding._forget_duration, bad_raw)

        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            encoding.write_raw_window(good_raw, "90.00", "110.00")
            encoding.write_raw_window(bad_raw, "200.00", "220.00")

        self._write_csv([
            {
                "rank": "1", "title": "Default Good", "artist": "Artist A",
                "url": f"https://www.youtube.com/watch?v={good_id}",
                "peak": "", "is_new_entry": "false",
                "start": "00:01:00", "end": "00:01:15",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "200000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
            {
                "rank": "2", "title": "Default Bad", "artist": "Artist B",
                "url": f"https://www.youtube.com/watch?v={bad_id}",
                "peak": "", "is_new_entry": "false",
                "start": "00:01:00", "end": "00:01:15",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "100000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        pick_mock, download_calls, _, _, saved_rows = self._run_offline_csv(
            pick_return=(72.0, 87.0),
        )

        pick_mock.assert_called_once_with(
            f"https://www.youtube.com/watch?v={bad_id}",
            extra_excluded=[(200.0, 220.0)],
        )
        self.assertEqual(len(download_calls), 1)
        self.assertEqual(download_calls[0][1], f"https://www.youtube.com/watch?v={bad_id}")
        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            self.assertEqual(encoding.read_raw_window(good_raw), ("90.00", "105.00"))
        by_title = {r["title"]: r for r in saved_rows}
        self.assertEqual((by_title["Default Good"]["start"], by_title["Default Good"]["end"]), ("90.00", "105.00"))
        self.assertEqual((by_title["Default Bad"]["start"], by_title["Default Bad"]["end"]), ("72.00", "87.00"))

    def test_saved_csv_cache_miss_validates_downloaded_clip_and_repicks_non_song(self):
        outro_id = "miss1234567"
        self._write_csv([
            {
                "rank": "1", "title": "Saved Outro", "artist": "Artist C",
                "url": f"https://www.youtube.com/watch?v={outro_id}",
                "peak": "", "is_new_entry": "false",
                "start": "176.12", "end": "196.12",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "300000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        download_calls = []
        saved_songs = []

        def fake_download(rank, url, start, end, min_height=None):
            download_calls.append((rank, url, start, end))
            if len(download_calls) == 1:
                return _write_mp4_from_samples(
                    _tone_segment(15.0, -25.0),
                    str(self.raw_dir / f"{outro_id}_bad_1080p.mp4"),
                )
            return _write_mp4_from_samples(
                _tone_segment(15.0, -10.0),
                str(self.raw_dir / f"{outro_id}_good_1080p.mp4"),
            )

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            pick_mock = stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(85.0, 100.0)))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state", side_effect=lambda s, *a, **kw: saved_songs.extend(dict(x) for x in s)))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        pick_mock.assert_called_once_with(
            f"https://www.youtube.com/watch?v={outro_id}",
            extra_excluded=[(176.12, 191.12)],
        )
        self.assertEqual(len(download_calls), 2)
        self.assertEqual((download_calls[0][2], download_calls[0][3]), ("176.12", "191.12"))
        self.assertEqual((download_calls[1][2], download_calls[1][3]), ("85.00", "100.00"))
        self.assertEqual((saved_songs[0]["start"], saved_songs[0]["end"]), ("85.00", "100.00"))
        self.assertFalse((self.raw_dir / f"{outro_id}_bad_1080p.mp4").exists())

    def test_fresh_default_window_download_retries_and_blocks_invalid_clip_from_encoding(self):
        vid = "frsh1234567"
        self._write_csv([
            {
                "rank": "1", "title": "Fresh Bad", "artist": "Artist E",
                "url": f"https://www.youtube.com/watch?v={vid}",
                "peak": "", "is_new_entry": "false",
                "start": "00:01:00", "end": "00:01:15",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "150000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        bad_first = self.raw_dir / f"{vid}_first_1080p.mp4"
        bad_second = self.raw_dir / f"{vid}_second_1080p.mp4"
        download_calls = []

        def fake_download(rank, url, start, end, min_height=None):
            download_calls.append((start, end))
            if len(download_calls) == 1:
                return _write_mp4_from_samples(_tone_segment(15.0, -25.0), str(bad_first))
            return _write_truncated_audio_mp4(str(bad_second), video_s=15.0, audio_s=13.8)

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            pick_mock = stack.enter_context(mock.patch.object(
                pipeline, "pick_clip", side_effect=[(60.0, 75.0), (95.0, 110.0)],
            ))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            concat_mock = stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "rank 1 Fresh Bad by Artist E: clip failed song-section check"),
            ):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        self.assertEqual(pick_mock.call_count, 2)
        self.assertEqual(pick_mock.call_args_list[1].kwargs.get("extra_excluded"), [(60.0, 75.0)])
        self.assertEqual(download_calls, [("60.00", "75.00"), ("95.00", "110.00")])
        encode_mock.assert_not_called()
        concat_mock.assert_not_called()
        self.assertFalse(bad_first.exists())
        self.assertFalse(bad_second.exists())

    def _run_paired_stage(self, rows, *, aligned_ranks, download=None, stop=None):
        """
        Run offline with pair-destined songs whose studio pairing aligns only for `aligned_ranks`.
        `stop` is the error the ranked run must stop with.
        """
        pair_calls = []
        self.pair_hints = {}

        def fake_pair(song, visual_clip, out_clip, **kwargs):
            pair_calls.append((int(song["rank"]), str(visual_clip)))
            self.pair_hints[int(song["rank"])] = kwargs.get("hint_offset_s")
            if int(song["rank"]) not in aligned_ranks:
                return str(visual_clip)
            return _write_mp4_from_samples(_tone_segment(15.0, -10.0), str(out_clip))

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
            stack.enter_context(mock.patch.object(pipeline.studio_audio, "should_pair_studio_audio", return_value=True))
            stack.enter_context(mock.patch.object(pipeline.studio_audio, "pair_clip_with_studio_audio", side_effect=fake_pair))
            pick_mock = stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(95.0, 110.0)))
            download_mock = stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", return_value="trans.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            self._write_csv(rows)
            if stop is not None:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, stop))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )
        encoded = {int(c.kwargs["rank"]): os.path.basename(c.args[1]) for c in encode_mock.call_args_list}
        return pick_mock, download_mock, encoded, pair_calls

    @staticmethod
    def _stage_row(rank, vid, start, end):
        return {
            "rank": str(rank), "title": f"Stage {rank}", "artist": "Artist S",
            "url": f"https://www.youtube.com/watch?v={vid}",
            "peak": "", "is_new_entry": "false",
            "start": start, "end": end,
            "years_on_chart": "1", "release_date": "2026.12.01",
            "last_views": str(300000 - rank), "last_rank": "",
            "views_baseline": "", "views_baseline_at": "",
        }

    def test_quiet_live_stage_is_judged_by_the_studio_audio_it_ships_with(self):
        cached_id = "stgc1234567"
        fresh_id = "stgf1234567"
        cached_raw = _write_mp4_from_samples(
            _tone_segment(15.0, -27.0), str(self.raw_dir / f"{cached_id}_1080p.mp4"),
        )
        self.addCleanup(encoding._forget_duration, cached_raw)
        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            encoding.write_raw_window(cached_raw, "83.00", "98.00")
        fresh_raw = str(self.raw_dir / f"{fresh_id}_1080p.mp4")

        def fake_download(rank, url, start, end, min_height=None):
            return _write_mp4_from_samples(_tone_segment(15.0, -27.0), fresh_raw)

        # The quiet live mix fails song-section checks on its own.
        self.assertIsNotNone(pipeline._clip_failure_reason(cached_raw))

        pick_mock, download_mock, encoded, pair_calls = self._run_paired_stage(
            [
                self._stage_row(1, cached_id, "83.00", "98.00"),
                self._stage_row(2, fresh_id, "142.00", "157.00"),
            ],
            aligned_ranks={1, 2},
            download=fake_download,
        )

        pick_mock.assert_not_called()
        self.assertEqual(download_mock.call_count, 1)
        self.assertEqual(encoded, {
            1: "studio_raw_rank1.mp4",
            2: "studio_raw_rank2.mp4",
        })
        self.assertIn((2, fresh_raw), pair_calls)
        self.assertEqual({rank for rank, _ in pair_calls}, {1, 2})
        self.assertTrue(list(self.raw_dir.glob(f"{cached_id}_*.mp4")))

    def test_studio_pairing_hint_is_the_downloaded_clip_start(self):
        vid = "stgh1234567"

        def fake_download(rank, url, start, end, min_height=None):
            raw = _write_mp4_from_samples(_tone_segment(15.0, -27.0), str(self.raw_dir / f"{vid}_1080p.mp4"))
            # A leading-silence shift moves the downloaded window past the CSV start.
            encoding.write_raw_window(raw, "143.20", "158.20")
            return raw

        self._run_paired_stage(
            [self._stage_row(1, vid, "142.00", "157.00")],
            aligned_ranks={1},
            download=fake_download,
        )

        self.assertEqual(self.pair_hints, {1: 143.2})

    def test_stage_whose_shipped_audio_fails_is_never_rendered(self):
        vid = "stgu1234567"
        downloads = []

        def fake_download(rank, url, start, end, min_height=None):
            downloads.append((start, end))
            out = self.raw_dir / f"{vid}_{len(downloads)}_1080p.mp4"
            return _write_mp4_from_samples(_tone_segment(15.0, -27.0), str(out))

        pick_mock, _, encoded, pair_calls = self._run_paired_stage(
            [self._stage_row(1, vid, "83.00", "98.00")],
            aligned_ranks=set(),
            download=fake_download,
            stop="rank 1 Stage 1 by Artist S: clip failed song-section check",
        )

        self.assertEqual(downloads, [("83.00", "98.00"), ("95.00", "110.00")])
        pick_mock.assert_called_once()
        self.assertEqual(len(pair_calls), 2)
        self.assertEqual(encoded, {})

    def test_saved_csv_retry_blocks_truncated_download_and_accepts_one_arg_pick_mock(self):
        vid = "trnc1234567"
        self._write_csv([
            {
                "rank": "1", "title": "Truncated Retry", "artist": "Artist F",
                "url": f"https://www.youtube.com/watch?v={vid}",
                "peak": "", "is_new_entry": "false",
                "start": "170.00", "end": "185.00",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "120000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        bad_first = self.raw_dir / f"{vid}_1_1080p.mp4"
        bad_second = self.raw_dir / f"{vid}_2_1080p.mp4"
        download_calls = []

        def fake_download(rank, url, start, end, min_height=None):
            download_calls.append((start, end))
            if len(download_calls) == 1:
                return _write_mp4_from_samples(_tone_segment(15.0, -25.0), str(bad_first))
            return _write_truncated_audio_mp4(str(bad_second), video_s=15.0, audio_s=13.8)

        pick_urls = []

        def one_arg_pick(url):
            pick_urls.append(url)
            return 80.0, 95.0

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", side_effect=one_arg_pick))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "rank 1 Truncated Retry by Artist F: clip failed song-section check"),
            ):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        self.assertEqual(pick_urls, [f"https://www.youtube.com/watch?v={vid}"])
        self.assertEqual(download_calls, [("170.00", "185.00"), ("80.00", "95.00")])
        encode_mock.assert_not_called()
        self.assertFalse(bad_first.exists())
        self.assertFalse(bad_second.exists())

    def test_invalid_cache_replacement_blocks_truncated_download_and_removes_bad_files(self):
        vid = "crep1234567"
        bad_cached = _write_mp4_from_samples(
            _tone_segment(20.0, -25.0),
            str(self.raw_dir / f"{vid}_1080p.mp4"),
        )
        self.addCleanup(encoding._forget_duration, bad_cached)
        self._write_csv([
            {
                "rank": "1", "title": "Bad Cache Replace", "artist": "Artist G",
                "url": f"https://www.youtube.com/watch?v={vid}",
                "peak": "", "is_new_entry": "false",
                "start": "176.00", "end": "196.00",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "110000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        bad_rep_1 = self.raw_dir / f"{vid}_rep1_1080p.mp4"
        bad_rep_2 = self.raw_dir / f"{vid}_rep2_1080p.mp4"
        download_calls = []

        def fake_download(rank, url, start, end, min_height=None):
            download_calls.append((start, end))
            target = bad_rep_1 if len(download_calls) == 1 else bad_rep_2
            return _write_truncated_audio_mp4(str(target), video_s=15.0, audio_s=13.8)

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            pick_mock = stack.enter_context(mock.patch.object(
                pipeline, "pick_clip", side_effect=[(70.0, 85.0), (100.0, 115.0)],
            ))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "rank 1 Bad Cache Replace by Artist G: clip failed song-section check"),
            ):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        self.assertEqual(pick_mock.call_count, 2)
        self.assertEqual(download_calls, [("70.00", "85.00"), ("100.00", "115.00")])
        encode_mock.assert_not_called()
        self.assertFalse(os.path.exists(bad_cached))
        self.assertFalse(bad_rep_1.exists())
        self.assertFalse(bad_rep_2.exists())

    def test_failed_fresh_download_exception_retries_with_extra_excluded_and_succeeds(self):
        vid = "dlrt1234567"
        self._write_csv([
            {
                "rank": "1", "title": "Download Retry", "artist": "Artist H",
                "url": f"https://www.youtube.com/watch?v={vid}",
                "peak": "", "is_new_entry": "false",
                "start": "00:01:00", "end": "00:01:15",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "140000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        good_second = self.raw_dir / f"{vid}_good_1080p.mp4"
        download_calls = []
        saved_songs = []

        def fake_download(rank, url, start, end, min_height=None):
            download_calls.append((start, end))
            if len(download_calls) == 1:
                raise RuntimeError("DOWNLOAD failed: audio track does not cover video")
            return _write_mp4_from_samples(_tone_segment(15.0, -10.0), str(good_second))

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            pick_mock = stack.enter_context(mock.patch.object(
                pipeline, "pick_clip", side_effect=[(60.0, 75.0), (85.0, 100.0)],
            ))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state", side_effect=lambda s, *a, **kw: saved_songs.extend(dict(x) for x in s)))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        self.assertEqual(pick_mock.call_count, 2)
        self.assertEqual(pick_mock.call_args_list[1].kwargs.get("extra_excluded"), [(60.0, 75.0)])
        self.assertEqual(download_calls, [("60.00", "75.00"), ("85.00", "100.00")])
        encode_mock.assert_called_once()
        self.assertEqual((saved_songs[0]["start"], saved_songs[0]["end"]), ("85.00", "100.00"))

    def test_retry_without_metadata_or_probe_audio_steps_past_failed_window(self):
        vid = "nomd1234567"
        self._write_csv([
            {
                "rank": "1", "title": "No Meta Retry", "artist": "Artist I",
                "url": f"https://www.youtube.com/watch?v={vid}",
                "peak": "", "is_new_entry": "false",
                "start": "00:01:00", "end": "00:01:15",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "130000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        good_second = self.raw_dir / f"{vid}_good_1080p.mp4"
        download_calls = []
        saved_songs = []

        def fake_download(rank, url, start, end, min_height=None):
            download_calls.append((start, end))
            if len(download_calls) == 1:
                raise RuntimeError("DOWNLOAD failed: section audio missing")
            return _write_mp4_from_samples(_tone_segment(15.0, -10.0), str(good_second))

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(heatmap, "_fetch_watch_metadata", return_value=(None, None, None)))
            stack.enter_context(mock.patch.object(heatmap, "_fetch_probe_audio", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state", side_effect=lambda s, *a, **kw: saved_songs.extend(dict(x) for x in s)))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        self.assertEqual(download_calls, [("60.00", "75.00"), ("75.00", "90.00")])
        encode_mock.assert_called_once()
        self.assertEqual((saved_songs[0]["start"], saved_songs[0]["end"]), ("75.00", "90.00"))

    def test_nonexistent_mock_cached_path_skips_song_section_validation(self):
        self._write_csv([
            {
                "rank": "1", "title": "Mock Cached", "artist": "Artist D",
                "url": "https://www.youtube.com/watch?v=mock1234567",
                "peak": "", "is_new_entry": "false",
                "start": "60.00", "end": "75.00",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "100000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value="dummy/nonexistent_1080p.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
            val_spy = stack.enter_context(mock.patch.object(pipeline.song_section, "evaluate_song_clip"))
            pick_mock = stack.enter_context(mock.patch.object(pipeline, "pick_clip"))
            dl_mock = stack.enter_context(mock.patch.object(pipeline, "download_song"))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        val_spy.assert_not_called()
        pick_mock.assert_not_called()
        dl_mock.assert_not_called()

    def test_invalid_cached_clip_excludes_saved_window_cleans_orphans_and_repicks_once(self):
        from render import audio_classifier
        from tests.test_song_section import _uniform_semantic_profile

        vid = "semc1234567"
        url = f"https://www.youtube.com/watch?v={vid}"
        cached_path = _write_mp4_from_samples(
            _tone_segment(15.5, -10.0),
            str(self.raw_dir / f"{vid}_1080p.mp4"),
        )
        self.addCleanup(encoding._forget_duration, cached_path)

        window_file = self.raw_dir / f"{vid}.window"
        quality_file = self.raw_dir / f"{vid}.quality.json"
        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            encoding.write_raw_window(cached_path, "15.00", "30.00")
        quality_file.write_text('{"max_height": 1080}', encoding="utf-8")

        self._write_csv([
            {
                "rank": "1", "title": "Narrative MV", "artist": "Artist J",
                "url": url,
                "peak": "", "is_new_entry": "false",
                "start": "15.00", "end": "30.00",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "180000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        bad_sem = _uniform_semantic_profile(
            15.0,
            music=0.85,
            vocal=0.04,
            overrides={f: {"music": 0.10, "speech": 0.78} for f in range(5, 11)},
        )
        good_sem = _uniform_semantic_profile(15.0, music=0.94, vocal=0.05)

        pre_download_state = {}
        download_calls = []
        saved_songs = []
        sem_state = {"downloaded": False}

        def fake_analyze(samples, sample_rate=16000):
            return good_sem if sem_state["downloaded"] else bad_sem

        def fake_download(rank, dl_url, start, end, min_height=None):
            pre_download_state["mp4_exists"] = os.path.exists(cached_path)
            pre_download_state["window_exists"] = window_file.exists()
            pre_download_state["quality_exists"] = quality_file.exists()
            download_calls.append((start, end))
            sem_state["downloaded"] = True
            new_path = _write_mp4_from_samples(
                _tone_segment(15.5, -10.0),
                str(self.raw_dir / f"{vid}_1080p.mp4"),
            )
            encoding.write_raw_window(new_path, start, end)
            return new_path

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(audio_classifier, "ENABLED", True))
            stack.enter_context(mock.patch.object(audio_classifier, "analyze_pcm", side_effect=fake_analyze))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            pick_mock = stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(80.0, 95.0)))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state", side_effect=lambda s, *a, **kw: saved_songs.extend(dict(x) for x in s)))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        self.assertEqual(
            pre_download_state,
            {"mp4_exists": False, "window_exists": False, "quality_exists": False},
        )
        pick_mock.assert_called_once_with(url, extra_excluded=[(15.0, 30.0)])
        self.assertEqual(download_calls, [("80.00", "95.00")])
        encode_mock.assert_called_once()
        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            self.assertEqual(encoding.read_raw_window(cached_path), ("80.00", "95.00"))
        self.assertEqual((saved_songs[0]["start"], saved_songs[0]["end"]), ("80.00", "95.00"))

    def test_invalid_cached_clip_without_window_sidecar_skips_csv_exclusion(self):
        vid = "nowi1234567"
        url = f"https://www.youtube.com/watch?v={vid}"
        bad_cached = _write_mp4_from_samples(
            _tone_segment(15.5, -25.0),
            str(self.raw_dir / f"{vid}_1080p.mp4"),
        )
        self.addCleanup(encoding._forget_duration, bad_cached)
        quality_file = self.raw_dir / f"{vid}.quality.json"
        quality_file.write_text('{"max_height": 1080}', encoding="utf-8")

        self._write_csv([
            {
                "rank": "1", "title": "Legacy Cache", "artist": "Artist K",
                "url": url,
                "peak": "", "is_new_entry": "false",
                "start": "176.00", "end": "196.00",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "150000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        quality_existed_at_download = []

        def fake_download(rank, dl_url, start, end, min_height=None):
            quality_existed_at_download.append(quality_file.exists())
            return _write_mp4_from_samples(
                _tone_segment(15.5, -10.0),
                str(self.raw_dir / f"{vid}_1080p.mp4"),
            )

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            pick_mock = stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(64.0, 79.0)))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        pick_mock.assert_called_once_with(url)
        self.assertEqual(quality_existed_at_download, [False])

    def test_invalid_cached_clip_double_failure_excludes_both_windows_and_cleans_sidecars(self):
        vid = "dblf1234567"
        url = f"https://www.youtube.com/watch?v={vid}"
        bad_cached = _write_mp4_from_samples(
            _tone_segment(15.5, -25.0),
            str(self.raw_dir / f"{vid}_1080p.mp4"),
        )
        self.addCleanup(encoding._forget_duration, bad_cached)

        window_file = self.raw_dir / f"{vid}.window"
        quality_file = self.raw_dir / f"{vid}.quality.json"
        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            encoding.write_raw_window(bad_cached, "12.00", "27.00")
        quality_file.write_text('{"max_height": 1080}', encoding="utf-8")

        self._write_csv([
            {
                "rank": "1", "title": "Double Fail", "artist": "Artist L",
                "url": url,
                "peak": "", "is_new_entry": "false",
                "start": "12.00", "end": "27.00",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "100000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        download_calls = []

        def fake_download(rank, dl_url, start, end, min_height=None):
            download_calls.append((start, end))
            target = str(self.raw_dir / f"{vid}_1080p.mp4")
            _write_mp4_from_samples(_tone_segment(15.5, -25.0), target)
            encoding.write_raw_window(target, start, end)
            quality_file.write_text('{"max_height": 1080}', encoding="utf-8")
            return target

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            pick_mock = stack.enter_context(mock.patch.object(
                pipeline, "pick_clip", side_effect=[(70.0, 85.0), (105.0, 120.0)],
            ))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "rank 1 Double Fail by Artist L: clip failed song-section check"),
            ):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        self.assertEqual(pick_mock.call_count, 2)
        self.assertEqual(
            pick_mock.call_args_list[0],
            mock.call(url, extra_excluded=[(12.0, 27.0)]),
        )
        self.assertEqual(
            pick_mock.call_args_list[1],
            mock.call(url, extra_excluded=[(12.0, 27.0), (70.0, 85.0)]),
        )
        self.assertEqual(download_calls, [("70.00", "85.00"), ("105.00", "120.00")])
        encode_mock.assert_not_called()
        self.assertFalse((self.raw_dir / f"{vid}_1080p.mp4").exists())
        self.assertFalse(window_file.exists())
        self.assertFalse(quality_file.exists())

    def test_remove_orphaned_raw_sidecars_preserves_sidecars_while_variant_exists(self):
        vid = "keep1234567"
        raw_1080 = self.raw_dir / f"{vid}_1080p.mp4"
        raw_720 = self.raw_dir / f"{vid}_720p.mp4"
        staging = self.raw_dir / f"{vid}.download.tmp.mp4"
        window_file = self.raw_dir / f"{vid}.window"
        quality_file = self.raw_dir / f"{vid}.quality.json"

        raw_1080.write_bytes(b"1080")
        raw_720.write_bytes(b"720")
        staging.write_bytes(b"tmp")
        window_file.write_text("40.00\n55.00\n", encoding="utf-8")
        quality_file.write_text('{"max_height": 1080}', encoding="utf-8")

        with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
            encoding._remove_raw_variant(str(raw_720))
            encoding.remove_orphaned_raw_sidecars(str(raw_720))
            self.assertTrue(raw_1080.exists())
            self.assertTrue(window_file.exists())
            self.assertTrue(quality_file.exists())

            encoding._remove_raw_variant(str(staging))
            encoding.remove_orphaned_raw_sidecars(str(staging))
            self.assertTrue(raw_1080.exists())
            self.assertTrue(window_file.exists())
            self.assertTrue(quality_file.exists())

            encoding._remove_raw_variant(str(raw_1080))
            encoding.remove_orphaned_raw_sidecars(str(raw_1080))
            self.assertFalse(raw_1080.exists())
            self.assertFalse(window_file.exists())
            self.assertFalse(quality_file.exists())

    def test_invalid_legacy_cached_clip_preserves_beside_window_on_migration_and_cleans_it(self):
        vid = "legc1234567"
        url = f"https://www.youtube.com/watch?v={vid}"
        legacy_mp4 = _write_mp4_from_samples(
            _tone_segment(15.5, -25.0),
            str(self.raw_dir / f"{vid}.mp4"),
        )
        self.addCleanup(encoding._forget_duration, legacy_mp4)

        legacy_window = self.raw_dir / f"{vid}.mp4.window"
        legacy_window.write_text("60.00\n75.00\n", encoding="utf-8")
        canonical_window = self.raw_dir / f"{vid}.window"
        self.assertFalse(canonical_window.exists())

        self._write_csv([
            {
                "rank": "1", "title": "Legacy Beside Window", "artist": "Artist M",
                "url": url,
                "peak": "", "is_new_entry": "false",
                "start": "00:01:00", "end": "00:01:15",
                "years_on_chart": "1", "release_date": "2026.12.01",
                "last_views": "120000", "last_rank": "",
                "views_baseline": "", "views_baseline_at": "",
            },
        ])

        pre_download_state = {}
        download_calls = []

        def fake_download(rank, dl_url, start, end, min_height=None):
            pre_download_state["legacy_window_exists"] = legacy_window.exists()
            pre_download_state["canonical_window_exists"] = canonical_window.exists()
            download_calls.append((start, end))
            return _write_mp4_from_samples(
                _tone_segment(15.5, -10.0),
                str(self.raw_dir / f"{vid}_1080p.mp4"),
            )

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 1.0},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            pick_mock = stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(85.0, 100.0)))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )

        pick_mock.assert_called_once_with(url, extra_excluded=[(60.0, 75.0)])
        self.assertEqual(download_calls, [("85.00", "100.00")])
        self.assertEqual(
            pre_download_state,
            {"legacy_window_exists": False, "canonical_window_exists": False},
        )
        self.assertFalse(legacy_window.exists())


class PipelineSurvivorAssemblyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clips_dir = self.root / "clips"
        self.clips_dir.mkdir()
        self.csv_path = self.root / "songs.csv"

    def _write_csv(self, count, video_rank=None):
        fieldnames = [
            "rank", "title", "artist", "url", "peak", "is_new_entry",
            "start", "end", "years_on_chart", "release_date",
            "last_views", "last_rank", "views_baseline", "views_baseline_at",
        ]
        video_rank = video_rank or {}
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank in range(1, count + 1):
                writer.writerow({
                    "rank": str(rank),
                    "title": f"Song {rank}",
                    "artist": f"Artist {rank}",
                    "url": f"https://www.youtube.com/watch?v=vid{video_rank.get(rank, rank):08d}",
                    "peak": str(rank),
                    "is_new_entry": "false",
                    "start": "60.00",
                    "end": "75.00",
                    "years_on_chart": "1",
                    "release_date": "2026.12.01",
                    "last_views": str((count - rank + 1) * 100000),
                    "last_rank": "",
                    "views_baseline": "",
                    "views_baseline_at": "",
                })

    def _run_assembly(
        self,
        count,
        *,
        transition_duration=0.6,
        fail_download_ranks=(),
        fail_encode_ranks=(),
        fail_boundary_encode_ranks=(),
        fail_transition_pairs=(),
        stop_on_boundary_rank=None,
        stop_on_transition_pair=None,
        stop_after_encode_rank=None,
        stop_on_assembly=False,
        concat_hook=None,
        ranked=True,
        fail_audio_ranks=(),
        fetch_metadata=None,
        video_rank=None,
        real_save=False,
        stop=None,
    ):
        # An unranked chart keeps the survivor repair path: a ranked lineup
        # stops on the first missing entry. `stop` is the error a ranked run
        # must stop with; `fetch_metadata` makes the run fetch live metadata.
        if not ranked:
            self.csv_path = self.root / "test_unranked.csv"
        self._write_csv(count, video_rank)
        self.csv_before = self.csv_path.read_bytes()
        self.download_ranks = []
        encode_calls = []
        transition_pairs = []
        concat_calls = []
        save_calls = []
        encode_counts = {}
        stop_state = {"requested": False}
        fail_trans_set = {(str(a), str(b)) for a, b in fail_transition_pairs}
        stop_trans_pair = (
            (str(stop_on_transition_pair[0]), str(stop_on_transition_pair[1]))
            if stop_on_transition_pair is not None
            else None
        )

        def fake_download(rank, url, start, end, min_height=None):
            self.download_ranks.append(str(rank))
            if str(rank) in {str(r) for r in fail_download_ranks}:
                raise RuntimeError("Private video")
            return f"raw_{rank}.mp4"

        def fake_audio_gate(path):
            rank = os.path.basename(path).removeprefix("raw_").removesuffix(".mp4")
            return "quiet_p80(-25.0dB)" if rank in {str(r) for r in fail_audio_ranks} else None

        def fake_encode(style, raw_clip, **kwargs):
            rank = str(kwargs["rank"])
            encode_counts[rank] = encode_counts.get(rank, 0) + 1
            call_num = encode_counts[rank]
            encode_calls.append((rank, kwargs["head_trim"], kwargs["tail_trim"], call_num))
            if call_num == 1 and rank in {str(r) for r in fail_encode_ranks}:
                raise RuntimeError("initial encode failed")
            if call_num > 1 and rank in {str(r) for r in fail_boundary_encode_ranks}:
                if stop_on_boundary_rank is not None and rank == str(stop_on_boundary_rank):
                    stop_state["requested"] = True
                    raise RuntimeError("stopped by user (Ctrl+C)")
                raise RuntimeError("boundary encode failed")
            if call_num == 1 and stop_after_encode_rank is not None and rank == str(stop_after_encode_rank):
                stop_state["requested"] = True
            return f"seg_{rank}_v{call_num}.mp4"

        def fake_transition(raw_a, raw_b, *args, **kwargs):
            rank_a = raw_a.removeprefix("raw_").removesuffix(".mp4")
            rank_b = raw_b.removeprefix("raw_").removesuffix(".mp4")
            pair = (rank_a, rank_b)
            transition_pairs.append(pair)
            if stop_trans_pair is not None and pair == stop_trans_pair:
                stop_state["requested"] = True
                raise RuntimeError("stopped by user (Ctrl+C)")
            if pair in fail_trans_set:
                raise RuntimeError(f"transition {rank_a}->{rank_b} failed")
            return f"trans_{rank_a}_{rank_b}.mp4"

        def fake_concat(pieces, **kwargs):
            concat_calls.append(list(pieces))
            if concat_hook is not None:
                concat_hook(kwargs["output_path"], stop_state)

        real_save_run_state = pipeline.save_run_state

        def fake_save(songs, *args, **kwargs):
            save_calls.append(list(songs))
            if real_save:
                real_save_run_state(songs, *args, **kwargs)

        orig_song_piece = pipeline.SongPiece

        def spy_song_piece(*args, **kwargs):
            if stop_on_assembly:
                stop_state["requested"] = True
            return orig_song_piece(*args, **kwargs)

        stdout_buf = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(
                pipeline, "_select_backend", return_value=(fetch_metadata or (lambda urls: {}), lambda *a, **k: []),
            ))
            stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", side_effect=fake_audio_gate))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": transition_duration},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", side_effect=fake_transition))
            stack.enter_context(mock.patch.object(pipeline, "SongPiece", side_effect=spy_song_piece))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips", side_effect=fake_concat))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state", side_effect=fake_save))
            stack.enter_context(mock.patch.object(pipeline.shutdown, "requested", side_effect=lambda: stop_state["requested"]))
            if not ranked:
                stack.enter_context(mock.patch.object(pipeline.config, "CHARTS_DIR", self.root))
                stack.enter_context(mock.patch("charts.load_definition", return_value={
                    "name": "test_unranked", "genre": "kpop", "metric": "newest",
                    "window_days": None, "ranked": False,
                }))
            if stop is not None:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, stop))
            with contextlib.redirect_stdout(stdout_buf):
                try:
                    pipeline.run_pipeline(
                        csv_file=str(self.csv_path),
                        offline=fetch_metadata is None,
                        download_workers=1,
                        encode_workers=1,
                    )
                finally:
                    self.last_save_calls = save_calls

        return encode_calls, transition_pairs, concat_calls, stdout_buf.getvalue()

    def _effective_duration(self, pieces, transition_duration):
        total = 0.0
        for piece in pieces:
            total += heatmap.CLIP_DURATION - piece.head_trim - piece.tail_trim
            if piece.transition_after is not None:
                total += transition_duration
        return total

    def test_chart_run_passes_verify_live_true_before_title_cleaning_and_prefetch(self):
        charts_dir = self.root / "charts"
        definition = {
            "name": "test_live",
            "genre": "kpop",
            "metric": "newest",
            "window_days": None,
            "limit": 5,
            "ranked": False,
        }
        live_result = [{
            "id": "live1234567",
            "title": "Live Song",
            "uploader": "Artist A",
            "views": 1000,
            "upload_date": "20261201",
            "duration": 0,
            "release_year": 2026,
            "release_date": "2026.12.01",
            "years_on_chart": 1,
            "url": "https://www.youtube.com/watch?v=live1234567",
        }]
        cleaned_urls = []
        prefetched_urls = []

        def fake_clean(songs):
            cleaned_urls.extend(s["url"] for s in songs)
            return songs

        orig_prefetch = pipeline.pre_fetch_all

        def spy_prefetch(songs, *args, **kwargs):
            prefetched_urls.extend(s["url"] for s in songs)
            return orig_prefetch(songs, *args, **kwargs)

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(pipeline.config, "CHARTS_DIR", charts_dir))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 0.6},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
            stack.enter_context(mock.patch.object(pipeline, "download_song", return_value="raw_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch("render.thumbnail.generate_chart_thumbnail"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            stack.enter_context(mock.patch("charts.load_definition", return_value=definition))
            compute_mock = stack.enter_context(mock.patch("charts.compute_chart", return_value=live_result))
            stack.enter_context(mock.patch("shared.title_cleaner.clean_titles", side_effect=fake_clean))
            stack.enter_context(mock.patch.object(pipeline, "pre_fetch_all", side_effect=spy_prefetch))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    chart_name="test_live",
                    limit=5,
                    download_workers=1,
                    encode_workers=1,
                )

        compute_mock.assert_called_once_with("test_live", limit=5, verify_live=True)
        self.assertEqual(cleaned_urls, ["https://www.youtube.com/watch?v=live1234567"])
        self.assertEqual(prefetched_urls, ["https://www.youtube.com/watch?v=live1234567"])

    def test_interior_single_failure_bridges_adjacent_survivors_without_boundary_reencode(self):
        t = 0.6
        encode_calls, transition_pairs, concat_calls, _ = self._run_assembly(
            5, transition_duration=t, ranked=False, fail_download_ranks=("3",),
        )

        self.assertEqual(len(encode_calls), 4)
        self.assertEqual(transition_pairs, [("5", "4"), ("4", "2"), ("2", "1")])
        self.assertEqual(len(concat_calls), 1)
        pieces = concat_calls[0]
        self.assertEqual(
            [(p.video_path, p.head_trim, p.tail_trim, p.transition_after) for p in pieces],
            [
                ("seg_5_v1.mp4", 0.0, t, "trans_5_4.mp4"),
                ("seg_4_v1.mp4", t, t, "trans_4_2.mp4"),
                ("seg_2_v1.mp4", t, t, "trans_2_1.mp4"),
                ("seg_1_v1.mp4", t, 0.0, None),
            ],
        )
        self.assertAlmostEqual(self._effective_duration(pieces, t), 4 * heatmap.CLIP_DURATION - 3 * t)

    def test_consecutive_interior_failures_bridge_surviving_neighbors(self):
        t = 0.6
        encode_calls, transition_pairs, concat_calls, _ = self._run_assembly(
            5, transition_duration=t, ranked=False, fail_download_ranks=("4", "3"),
        )

        self.assertEqual(len(encode_calls), 3)
        self.assertEqual(transition_pairs, [("5", "2"), ("2", "1")])
        pieces = concat_calls[0]
        self.assertEqual(
            [(p.video_path, p.head_trim, p.tail_trim, p.transition_after) for p in pieces],
            [
                ("seg_5_v1.mp4", 0.0, t, "trans_5_2.mp4"),
                ("seg_2_v1.mp4", t, t, "trans_2_1.mp4"),
                ("seg_1_v1.mp4", t, 0.0, None),
            ],
        )
        self.assertAlmostEqual(self._effective_duration(pieces, t), 3 * heatmap.CLIP_DURATION - 2 * t)

    def test_first_countdown_failure_reencodes_new_first_survivor_once(self):
        t = 0.6
        encode_calls, transition_pairs, concat_calls, _ = self._run_assembly(
            5, transition_duration=t, ranked=False, fail_download_ranks=("5",),
        )

        rank4_calls = [(h, tail, n) for r, h, tail, n in encode_calls if r == "4"]
        self.assertEqual(rank4_calls, [(t, t, 1), (0.0, t, 2)])
        self.assertEqual(transition_pairs, [("4", "3"), ("3", "2"), ("2", "1")])
        pieces = concat_calls[0]
        self.assertEqual(
            [(p.video_path, p.head_trim, p.tail_trim, p.transition_after) for p in pieces],
            [
                ("seg_4_v2.mp4", 0.0, t, "trans_4_3.mp4"),
                ("seg_3_v1.mp4", t, t, "trans_3_2.mp4"),
                ("seg_2_v1.mp4", t, t, "trans_2_1.mp4"),
                ("seg_1_v1.mp4", t, 0.0, None),
            ],
        )
        self.assertAlmostEqual(self._effective_duration(pieces, t), 4 * heatmap.CLIP_DURATION - 3 * t)

    def test_last_countdown_failure_reencodes_new_last_survivor_once(self):
        t = 0.6
        encode_calls, transition_pairs, concat_calls, _ = self._run_assembly(
            5, transition_duration=t, ranked=False, fail_download_ranks=("1",),
        )

        rank2_calls = [(h, tail, n) for r, h, tail, n in encode_calls if r == "2"]
        self.assertEqual(rank2_calls, [(t, t, 1), (t, 0.0, 2)])
        self.assertEqual(transition_pairs, [("5", "4"), ("4", "3"), ("3", "2")])
        pieces = concat_calls[0]
        self.assertEqual(
            [(p.video_path, p.head_trim, p.tail_trim, p.transition_after) for p in pieces],
            [
                ("seg_5_v1.mp4", 0.0, t, "trans_5_4.mp4"),
                ("seg_4_v1.mp4", t, t, "trans_4_3.mp4"),
                ("seg_3_v1.mp4", t, t, "trans_3_2.mp4"),
                ("seg_2_v2.mp4", t, 0.0, None),
            ],
        )
        self.assertAlmostEqual(self._effective_duration(pieces, t), 4 * heatmap.CLIP_DURATION - 3 * t)

    def test_both_endpoint_failures_reencode_both_new_endpoints(self):
        t = 0.6
        encode_calls, transition_pairs, concat_calls, _ = self._run_assembly(
            5, transition_duration=t, ranked=False, fail_download_ranks=("5", "1"),
        )

        self.assertEqual([(h, tail, n) for r, h, tail, n in encode_calls if r == "4"], [(t, t, 1), (0.0, t, 2)])
        self.assertEqual([(h, tail, n) for r, h, tail, n in encode_calls if r == "2"], [(t, t, 1), (t, 0.0, 2)])
        self.assertEqual(transition_pairs, [("4", "3"), ("3", "2")])
        pieces = concat_calls[0]
        self.assertEqual(
            [(p.video_path, p.head_trim, p.tail_trim, p.transition_after) for p in pieces],
            [
                ("seg_4_v2.mp4", 0.0, t, "trans_4_3.mp4"),
                ("seg_3_v1.mp4", t, t, "trans_3_2.mp4"),
                ("seg_2_v2.mp4", t, 0.0, None),
            ],
        )
        self.assertAlmostEqual(self._effective_duration(pieces, t), 3 * heatmap.CLIP_DURATION - 2 * t)

    def test_single_survivor_reencodes_once_to_zero_trims_and_zero_transitions(self):
        t = 0.6
        cases = [
            ("originally_first", ("2", "1"), "3"),
            ("originally_middle", ("3", "1"), "2"),
            ("originally_last", ("3", "2"), "1"),
        ]
        for label, failed_ranks, survivor_rank in cases:
            with self.subTest(label=label):
                encode_calls, transition_pairs, concat_calls, _ = self._run_assembly(
                    3, transition_duration=t, ranked=False, fail_download_ranks=failed_ranks,
                )
                survivor_calls = [(h, tail, n) for r, h, tail, n in encode_calls if r == survivor_rank]
                self.assertEqual(len(survivor_calls), 2)
                self.assertEqual(survivor_calls[1], (0.0, 0.0, 2))
                self.assertEqual(transition_pairs, [])
                self.assertEqual(len(concat_calls), 1)
                pieces = concat_calls[0]
                self.assertEqual(len(pieces), 1)
                self.assertEqual(pieces[0].video_path, f"seg_{survivor_rank}_v2.mp4")
                self.assertEqual((pieces[0].head_trim, pieces[0].tail_trim), (0.0, 0.0))
                self.assertIsNone(pieces[0].transition_after)
                self.assertAlmostEqual(self._effective_duration(pieces, t), heatmap.CLIP_DURATION)

    def test_cascading_boundary_reencode_failures_down_to_single_survivor(self):
        t = 0.6
        encode_calls, transition_pairs, concat_calls, output = self._run_assembly(
            4,
            transition_duration=t,
            ranked=False,
            fail_download_ranks=("4",),
            fail_boundary_encode_ranks=("3", "2"),
        )

        self.assertEqual([(h, tail, n) for r, h, tail, n in encode_calls if r == "1"], [(t, 0.0, 1), (0.0, 0.0, 2)])
        self.assertEqual(transition_pairs, [])
        self.assertEqual(len(concat_calls), 1)
        pieces = concat_calls[0]
        self.assertEqual(len(pieces), 1)
        self.assertEqual(pieces[0].video_path, "seg_1_v2.mp4")
        self.assertEqual((pieces[0].head_trim, pieces[0].tail_trim), (0.0, 0.0))
        self.assertIsNone(pieces[0].transition_after)
        self.assertIn("Rank 4: Song 4", output)
        self.assertIn("Rank 3: Song 3", output)
        self.assertIn("Rank 2: Song 2", output)

    def test_cascading_boundary_reencode_failures_down_to_zero_survivors_skips_concat(self):
        t = 0.6
        _, transition_pairs, concat_calls, output = self._run_assembly(
            3,
            transition_duration=t,
            ranked=False,
            fail_download_ranks=("3",),
            fail_boundary_encode_ranks=("2", "1"),
        )

        self.assertEqual(transition_pairs, [])
        self.assertEqual(concat_calls, [])
        self.assertEqual(self.last_save_calls, [])
        self.assertIn("Run summary", output)
        self.assertIn("Rank 3: Song 3", output)
        self.assertIn("Rank 2: Song 2", output)
        self.assertIn("Rank 1: Song 1", output)

    def test_boundary_reencode_breaks_immediately_when_shutdown_requested(self):
        t = 0.6
        encode_calls, transition_pairs, concat_calls, _ = self._run_assembly(
            4,
            transition_duration=t,
            ranked=False,
            fail_download_ranks=("4",),
            fail_boundary_encode_ranks=("3", "2", "1"),
            stop_on_boundary_rank="3",
        )

        # Rank 3 was attempted for boundary repair, then shutdown aborted before transitions, concat, or save.
        self.assertEqual([n for r, _, _, n in encode_calls if r == "3"], [1, 2])
        self.assertEqual([n for r, _, _, n in encode_calls if r == "2"], [1])
        self.assertEqual([n for r, _, _, n in encode_calls if r == "1"], [1])
        self.assertEqual(transition_pairs, [])
        self.assertEqual(concat_calls, [])
        self.assertEqual(self.last_save_calls, [])

    def test_failed_transition_encode_skips_concat_and_save_run_state(self):
        t = 0.6
        _, transition_pairs, concat_calls, output = self._run_assembly(
            5,
            transition_duration=t,
            ranked=False,
            fail_download_ranks=("3",),
            fail_transition_pairs=(("4", "2"),),
        )

        self.assertEqual(transition_pairs, [("5", "4"), ("4", "2"), ("2", "1")])
        self.assertEqual(concat_calls, [])
        self.assertEqual(self.last_save_calls, [])
        self.assertIn("ERROR:", output)
        self.assertIn("skipping compilation", output.lower())
        self.assertIn("Run summary", output)
        self.assertIn("Rank 3: Song 3", output)

    def _assert_ranked_stop(self, stop, *, prior, after_transitions=False, **faults):
        outputs = ("final_compilation.mp4", render_meta.SIDECAR_NAME, "thumbnail.jpg")
        out_dir = self.clips_dir / self.csv_path.stem
        for name in outputs:
            (out_dir / name).unlink(missing_ok=True)
        if prior:
            out_dir.mkdir(exist_ok=True)
            for name in outputs:
                (out_dir / name).write_bytes(f"prior {name}".encode())
        _, transition_pairs, concat_calls, _ = self._run_assembly(5, real_save=True, stop=stop, **faults)
        self.assertEqual(concat_calls, [])
        self.assertEqual(bool(transition_pairs), after_transitions)
        self.assertEqual(self.last_save_calls, [])
        self.assertEqual(self.csv_path.read_bytes(), self.csv_before)
        for name in outputs:
            if prior:
                self.assertEqual((out_dir / name).read_bytes(), f"prior {name}".encode())
            else:
                self.assertFalse((out_dir / name).exists())

    def test_ranked_failure_stops_before_outputs_and_keeps_prior_outputs_and_csv(self):
        cases = [
            ("interior download", {"fail_download_ranks": ("3",)}, "rank 3 Song 3 by Artist 3: Private video"),
            ("interior audio", {"fail_audio_ranks": ("3",)},
             r"rank 3 Song 3 by Artist 3: clip failed song-section check \(quiet_p80\(-25.0dB\)\)"),
            ("first encode", {"fail_encode_ranks": ("5",)}, "rank 5 Song 5 by Artist 5: initial encode failed"),
            ("last encode", {"fail_encode_ranks": ("1",)}, "rank 1 Song 1 by Artist 1: initial encode failed"),
        ]
        for label, faults, stop in cases:
            for prior in (False, True):
                with self.subTest(label=label, prior=prior):
                    self._assert_ranked_stop(stop, prior=prior, **faults)

    def test_ranked_audio_failure_retries_the_clip_once_before_stopping(self):
        self._assert_ranked_stop("rank 3 Song 3", prior=False, fail_audio_ranks=("3",))
        self.assertEqual(self.download_ranks.count("3"), 2)

    def test_ranked_metadata_fetch_failure_stops_before_download(self):
        def fetch(urls):
            return {
                url: {"views": 1000, "release_year": 2026, "release_date": "2026.12.01", "years_on_chart": 1}
                for url in urls if not url.endswith("vid00000003")
            }

        self._assert_ranked_stop(
            "rank 3 Song 3 by Artist 3: metadata fetch failed", prior=True, fetch_metadata=fetch,
        )
        self.assertEqual(self.download_ranks, [])

    def test_ranked_missing_transition_stops_and_names_both_ranks(self):
        self._assert_ranked_stop(
            "rank 4 to rank 3: transition missing", prior=True, after_transitions=True,
            fail_transition_pairs=(("4", "3"),),
        )

    def test_ranked_duplicate_video_stops_at_equal_entry_count(self):
        self._assert_ranked_stop(
            "rank 2 Song 2 by Artist 2: video appears 2 times", prior=True, after_transitions=True,
            video_rank={2: 4},
        )

    def test_complete_ranked_lineup_assembles_every_entry_once_and_saves(self):
        t = 0.6
        encode_calls, transition_pairs, concat_calls, _ = self._run_assembly(5, transition_duration=t, real_save=True)
        self.assertEqual(len(encode_calls), 5)
        self.assertEqual(transition_pairs, [("5", "4"), ("4", "3"), ("3", "2"), ("2", "1")])
        self.assertEqual(
            [p.video_path for p in concat_calls[0]],
            ["seg_5_v1.mp4", "seg_4_v1.mp4", "seg_3_v1.mp4", "seg_2_v1.mp4", "seg_1_v1.mp4"],
        )
        self.assertEqual(len(self.last_save_calls), 1)
        self.assertEqual([s["rank"] for s in self.last_save_calls[0]], ["1", "2", "3", "4", "5"])
        with open(self.csv_path, newline="", encoding="utf-8") as f:
            self.assertEqual([row["last_rank"] for row in csv.DictReader(f)], ["1", "2", "3", "4", "5"])

    def test_shutdown_during_transition_encode_aborts_before_concat_and_save(self):
        t = 0.6
        _, transition_pairs, concat_calls, _ = self._run_assembly(
            4,
            transition_duration=t,
            stop_on_transition_pair=("4", "3"),
        )

        self.assertIn(("4", "3"), transition_pairs)
        self.assertEqual(concat_calls, [])
        self.assertEqual(self.last_save_calls, [])

    def test_shutdown_after_download_and_encode_aborts_before_repair_transitions_and_save(self):
        t = 0.6
        encode_calls, transition_pairs, concat_calls, _ = self._run_assembly(
            4,
            transition_duration=t,
            fail_download_ranks=("4",),
            stop_after_encode_rank="1",
        )

        # Rank 3 needs boundary repair after rank 4 fails, but shutdown aborts before repair starts.
        self.assertEqual([n for r, _, _, n in encode_calls if r == "3"], [1])
        self.assertEqual(transition_pairs, [])
        self.assertEqual(concat_calls, [])
        self.assertEqual(self.last_save_calls, [])

    def test_shutdown_during_final_assembly_skips_concat_and_save_run_state(self):
        t = 0.6
        _, transition_pairs, concat_calls, output = self._run_assembly(
            3,
            transition_duration=t,
            stop_on_assembly=True,
        )

        self.assertEqual(transition_pairs, [("3", "2"), ("2", "1")])
        self.assertEqual(concat_calls, [])
        self.assertEqual(self.last_save_calls, [])
        self.assertNotIn("Compilation saved", output)
        self.assertIn("Stopped by user (Ctrl+C)", output)

    def test_shutdown_during_concat_cleans_up_output_and_skips_save_run_state(self):
        t = 0.6

        # Case 1: concatenate_clips writes output and returns after shutdown is requested.
        written_paths = []

        def stop_and_return(output_path, stop_state):
            Path(output_path).write_bytes(b"partial-return")
            written_paths.append(Path(output_path))
            stop_state["requested"] = True

        _, _, concat_calls, output = self._run_assembly(
            2, transition_duration=t, concat_hook=stop_and_return,
        )
        self.assertEqual(len(concat_calls), 1)
        self.assertFalse(written_paths[0].exists())
        self.assertNotIn("Compilation saved", output)
        self.assertEqual(self.last_save_calls, [])
        self.assertIn("Stopped by user (Ctrl+C)", output)

        # Case 2: concatenate_clips writes a partial file and raises RuntimeError during shutdown.
        written_paths.clear()

        def stop_and_raise(output_path, stop_state):
            Path(output_path).write_bytes(b"partial-error")
            written_paths.append(Path(output_path))
            stop_state["requested"] = True
            raise RuntimeError("ffmpeg interrupted")

        _, _, concat_calls, output = self._run_assembly(
            2, transition_duration=t, concat_hook=stop_and_raise,
        )
        self.assertEqual(len(concat_calls), 1)
        self.assertFalse(written_paths[0].exists())
        self.assertNotIn("Compilation saved", output)
        self.assertEqual(self.last_save_calls, [])
        self.assertIn("Stopped by user (Ctrl+C)", output)

        # Case 3: non-shutdown RuntimeError from concatenate_clips still propagates.
        def non_shutdown_error(output_path, stop_state):
            raise RuntimeError("disk full")

        with self.assertRaisesRegex(RuntimeError, "disk full"):
            self._run_assembly(
                2, transition_duration=t, concat_hook=non_shutdown_error,
            )
        self.assertEqual(self.last_save_calls, [])


class PipelinePostRenderCleanupTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clips_root = self.root / "clips"
        self.clips_dir = self.clips_root / "songs"
        self.raw_dir = self.clips_root / "raw"
        self.clips_dir.mkdir(parents=True)
        self.raw_dir.mkdir(parents=True)
        self.csv_path = self.root / "songs.csv"
        rows = ["rank,title,artist,views,release_year,url,previous_rank,previous_views,badge,has_charted"]
        for rank in (1, 2):
            vid = f"vid0000000{rank}"
            rows.append(f"{rank},Song {rank},Artist {rank},1000,2026,https://www.youtube.com/watch?v={vid},,,,")
        self.csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    def _run_with_real_files(self, *, concat_behavior="ok", remove_side_effect=None):
        raw_1 = self.raw_dir / "vid00000001_1080p.mp4"
        raw_2 = self.raw_dir / "vid00000002_1080p.mp4"
        raw_1.write_bytes(b"raw-1")
        raw_2.write_bytes(b"raw-2")

        stale_seg = self.clips_dir / "seg_99_stale.mp4"
        stale_trans = self.clips_dir / "trans_99_98.mp4"
        thumb = self.clips_dir / "thumbnail.jpg"
        stale_seg.write_bytes(b"stale-seg")
        stale_trans.write_bytes(b"stale-trans")
        thumb.write_bytes(b"thumb")

        stop_state = {"requested": False}

        def fake_download(rank, url, *args, **kwargs):
            return str(raw_1 if str(rank) == "1" else raw_2)

        def fake_encode(style, raw_clip, **kwargs):
            rank = str(kwargs["rank"])
            p = self.clips_dir / f"seg_{rank}_song.mp4"
            p.write_bytes(b"segment-data")
            return str(p)

        def fake_transition(raw_a, raw_b, *args, **kwargs):
            p = self.clips_dir / "trans_2_1.mp4"
            p.write_bytes(b"transition-data")
            return str(p)

        def fake_concat(pieces, **kwargs):
            out = Path(kwargs["output_path"])
            if concat_behavior == "ok":
                out.write_bytes(b"compiled-video-bytes")
            elif concat_behavior == "empty":
                out.write_bytes(b"")
            elif concat_behavior == "fail":
                raise RuntimeError("concat exploded")
            elif concat_behavior == "shutdown":
                out.write_bytes(b"partial-before-stop")
                stop_state["requested"] = True

        stdout_buf = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_root)))
            stack.enter_context(mock.patch.object(pipeline.encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 0.6},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
            stack.enter_context(mock.patch.object(
                pipeline.song_section, "evaluate_song_clip", return_value=mock.Mock(passed=True),
            ))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", side_effect=fake_transition))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips", side_effect=fake_concat))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            stack.enter_context(mock.patch.object(pipeline.shutdown, "requested", side_effect=lambda: stop_state["requested"]))
            if remove_side_effect is not None:
                stack.enter_context(mock.patch.object(pipeline.os, "remove", side_effect=remove_side_effect))
            with contextlib.redirect_stdout(stdout_buf):
                pipeline.run_pipeline(
                    csv_file=str(self.csv_path),
                    offline=True,
                    download_workers=1,
                    encode_workers=1,
                )
        return stdout_buf.getvalue()

    def test_successful_render_records_clip_usage_and_cleans_intermediates(self):
        from datetime import date

        pipeline.encoding.record_clip_usage(["other000001"], used_date="2026-01-01", raw_cache_dir=self.raw_dir)
        output = self._run_with_real_files(concat_behavior="ok")

        today_iso = date.today().isoformat()
        self.assertEqual(
            pipeline.encoding.read_clip_usage(self.raw_dir),
            {
                "other000001": "2026-01-01",
                "vid00000001": today_iso,
                "vid00000002": today_iso,
            },
        )
        remaining = {p.name for p in self.clips_dir.iterdir()}
        self.assertEqual(remaining, {"final_compilation.mp4", "thumbnail.jpg"})
        self.assertTrue((self.raw_dir / "vid00000001_1080p.mp4").exists())
        self.assertTrue((self.raw_dir / "vid00000002_1080p.mp4").exists())
        self.assertIn("Cleaned 5 intermediate clip(s)", output)

    def test_failed_concat_shutdown_or_empty_compilation_skips_usage_and_cleanup(self):
        usage_file = self.raw_dir / ".clip_usage.json"

        self._run_with_real_files(concat_behavior="empty")
        self.assertFalse(usage_file.exists())
        self.assertTrue((self.clips_dir / "seg_1_song.mp4").exists())
        self.assertTrue((self.clips_dir / "trans_2_1.mp4").exists())

        with self.assertRaisesRegex(RuntimeError, "concat exploded"):
            self._run_with_real_files(concat_behavior="fail")
        self.assertFalse(usage_file.exists())
        self.assertTrue((self.clips_dir / "seg_1_song.mp4").exists())

        self._run_with_real_files(concat_behavior="shutdown")
        self.assertFalse(usage_file.exists())
        self.assertTrue((self.clips_dir / "seg_1_song.mp4").exists())

    def test_intermediate_unlink_oserror_warns_and_completes_summary(self):
        real_remove = os.remove

        def flaky_remove(path):
            if os.path.basename(path) == "seg_1_song.mp4":
                raise PermissionError("locked")
            real_remove(path)

        output = self._run_with_real_files(concat_behavior="ok", remove_side_effect=flaky_remove)
        self.assertIn("WARNING - Could not remove intermediate", output)
        self.assertIn("Run summary", output)
        self.assertTrue((self.clips_dir / "seg_1_song.mp4").exists())
        self.assertFalse((self.clips_dir / "seg_2_song.mp4").exists())
        self.assertFalse((self.clips_dir / "trans_2_1.mp4").exists())
        self.assertTrue((self.clips_dir / "final_compilation.mp4").exists())


class PipelinePublishedWindowFilterTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.charts_dir = self.root / "charts"
        self.clips_dir = self.root / "clips"
        self.charts_dir.mkdir()
        self.clips_dir.mkdir()
        self.csv_path = self.charts_dir / "kpop_new_week.csv"
        fieldnames = [
            "rank", "title", "artist", "url", "peak", "is_new_entry",
            "start", "end", "years_on_chart", "release_date",
            "last_views", "last_rank", "views_baseline", "views_baseline_at",
            "title_cleaned",
        ]
        rows = [
            ("1", "After Song", "Artist 1", "https://www.youtube.com/watch?v=after000001", "2026.12.06"),
            ("2", "End Song", "Artist 2", "https://www.youtube.com/watch?v=end00000002", "2026.12.05"),
            ("3", "Start Song", "Artist 3", "https://www.youtube.com/watch?v=start000003", "2026.11.29"),
            ("4", "Before Song", "Artist 4", "https://www.youtube.com/watch?v=before00004", "2026.11.28"),
        ]
        with self.csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rank, title, artist, url, rel in rows:
                writer.writerow({
                    "rank": rank,
                    "title": title,
                    "artist": artist,
                    "url": url,
                    "peak": rank,
                    "is_new_entry": "false",
                    "start": "00:01:00",
                    "end": "00:01:15",
                    "years_on_chart": "1",
                    "release_date": rel,
                    "last_views": "10000",
                    "last_rank": rank,
                    "views_baseline": "10000",
                    "views_baseline_at": "2026-12-05",
                    "title_cleaned": "true",
                })

    def _run_window_case(self, **pipeline_kwargs):
        from datetime import date
        from functools import partial

        import charts

        encoded_titles = []
        thumb_kwargs = {}

        def fake_encode(style, raw_clip, **kwargs):
            encoded_titles.append(kwargs["title"])
            return f"seg_{kwargs['rank']}.mp4"

        def fake_thumb(rows, output_path, **kwargs):
            thumb_kwargs.update(kwargs)
            return Path(output_path)

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(
                charts, "resolve_chart_target_date",
                partial(charts.resolve_chart_target_date, today=date(2026, 12, 7)),
            ))
            stack.enter_context(mock.patch.object(pipeline.config, "CHARTS_DIR", self.charts_dir))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 0.6},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
            stack.enter_context(mock.patch.object(pipeline, "download_song", return_value="raw.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", return_value="trans.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            self.save_run_state = stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            stack.enter_context(mock.patch("render.thumbnail.generate_chart_thumbnail", side_effect=fake_thumb))
            if pipeline_kwargs.pop("fail_compute", False):
                stack.enter_context(mock.patch("charts.compute_chart", side_effect=RuntimeError("quota")))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(download_workers=1, encode_workers=1, **pipeline_kwargs)
        return encoded_titles, thumb_kwargs, date(2026, 12, 5)

    def test_offline_csv_with_explicit_target_date_filters_published_window_and_forwards_thumb_date(self):
        encoded, thumb_kwargs, expected_date = self._run_window_case(
            csv_file=str(self.csv_path),
            offline=True,
            target_date="2026-12-05",
        )
        self.assertEqual(set(encoded), {"End Song", "Start Song"})
        self.assertEqual(thumb_kwargs.get("reference_date"), expected_date)

    def test_compute_chart_fallback_with_explicit_target_date_filters_published_window(self):
        encoded, thumb_kwargs, expected_date = self._run_window_case(
            chart_name="kpop_new_week",
            target_date="2026-12-05",
            fail_compute=True,
        )
        self.assertEqual(set(encoded), {"End Song", "Start Song"})
        self.assertEqual(thumb_kwargs.get("reference_date"), expected_date)

    def test_compute_chart_fallback_without_target_date_filters_completed_week(self):
        encoded, thumb_kwargs, _ = self._run_window_case(
            chart_name="kpop_new_week",
            fail_compute=True,
        )
        self.assertEqual(set(encoded), {"After Song", "End Song"})
        self.assertEqual(thumb_kwargs.get("reference_date").isoformat(), "2026-12-06")

    def test_offline_csv_only_rebuild_without_target_date_preserves_saved_rows(self):
        encoded, thumb_kwargs, _ = self._run_window_case(
            csv_file=str(self.csv_path),
            offline=True,
        )
        self.assertEqual(set(encoded), {"After Song", "End Song", "Start Song", "Before Song"})
        self.assertEqual(thumb_kwargs.get("reference_date").isoformat(), "2026-12-06")


class PipelineThumbnailHeroStateTest(unittest.TestCase):
    setUp = PipelinePublishedWindowFilterTest.setUp
    _run_window_case = PipelinePublishedWindowFilterTest._run_window_case

    def _run_with_stored_hero(self, stored_date, **pipeline_kwargs):
        with self.csv_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = [*reader.fieldnames, "thumbnail_hero"]
            rows = [{**row, "thumbnail_hero": stored_date if row["rank"] == "3" else ""} for row in reader]
        with (self.charts_dir / "kpop_alltime.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        hero_kwargs = {}

        def fake_resolve_hero(rows, **kwargs):
            hero_kwargs.update(kwargs)
            return mock.Mock(song={"url": "https://www.youtube.com/watch?v=end00000002"}, image=None)

        with mock.patch("render.thumbnail.resolve_hero", side_effect=fake_resolve_hero):
            self._run_window_case(
                chart_name="kpop_alltime", target_date="2026-12-07", fail_compute=True, **pipeline_kwargs,
            )
        saved = self.save_run_state.call_args.kwargs["thumbnail_hero"]
        return hero_kwargs["dynamic"], hero_kwargs["prior_hero"], hero_kwargs["current_hero"], saved

    def test_stored_hero_of_an_earlier_episode_is_the_prior_hero(self):
        result = self._run_with_stored_hero("2026-11-07")
        self.assertEqual(result, (
            True, "start000003", "", ("https://www.youtube.com/watch?v=end00000002", "2026-12-07"),
        ))

    def test_stored_hero_of_the_same_episode_is_kept(self):
        _, prior, current, _ = self._run_with_stored_hero("2026-12-07")
        self.assertEqual((prior, current), ("", "start000003"))

    def test_debut_ignores_the_stored_hero(self):
        _, prior, current, saved = self._run_with_stored_hero("2026-11-07", debut=True)
        self.assertEqual((prior, current), ("", ""))
        self.assertEqual(saved, ("https://www.youtube.com/watch?v=end00000002", "2026-12-07"))


class PipelineMovementAndBadgeIntegrityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.charts_dir = self.root / "charts"
        self.charts_dir.mkdir()
        self.clips_dir = self.root / "clips"
        self.clips_dir.mkdir()

    def _write_prior_csv(self, csv_path: Path, count: int):
        fieldnames = [
            "rank", "title", "artist", "url", "peak", "is_new_entry",
            "start", "end", "years_on_chart", "release_date",
            "last_views", "last_rank", "views_baseline", "views_baseline_at",
            "title_cleaned",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i in range(1, count + 1):
                writer.writerow({
                    "rank": str(i),
                    "title": f"Old Song {i}",
                    "artist": "Artist",
                    "url": f"https://www.youtube.com/watch?v=old{i:08d}",
                    "peak": str(i),
                    "is_new_entry": "false",
                    "start": "00:01:00",
                    "end": "00:01:15",
                    "years_on_chart": "2",
                    "release_date": "2024.01.01",
                    "last_views": str(10_000_000 - i * 1000),
                    "last_rank": str(i),
                    "views_baseline": "",
                    "views_baseline_at": "",
                    "title_cleaned": "true",
                })

    def _run_chart(self, results: list[dict], *, limit: int | None = None) -> dict[str, dict]:
        encoded_by_rank: dict[str, dict] = {}

        def fake_encode(style, raw_clip, **kwargs):
            encoded_by_rank[kwargs["rank"]] = dict(kwargs)
            return f"seg_{kwargs['rank']}.mp4"

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(pipeline.config, "CHARTS_DIR", self.charts_dir))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 0.6},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
            stack.enter_context(mock.patch.object(pipeline, "download_song", return_value="raw.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", return_value="trans.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            stack.enter_context(mock.patch("render.thumbnail.generate_chart_thumbnail"))
            stack.enter_context(mock.patch("charts.compute_chart", return_value=results))
            stack.enter_context(mock.patch("shared.title_cleaner.clean_titles", side_effect=lambda songs: songs))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    chart_name="kpop_alltime",
                    limit=limit,
                    download_workers=1,
                    encode_workers=1,
                )
        return encoded_by_rank

    def _result(self, url: str, views: int, title: str) -> dict:
        return {
            "url": url,
            "title": title,
            "uploader": "Artist",
            "views": views,
            "release_year": 2024,
            "release_date": "2024.01.01",
            "years_on_chart": 2,
        }

    def test_limit_run_preserves_rank_change_from_below_limit(self):
        self._write_prior_csv(self.charts_dir / "kpop_alltime.csv", 200)
        results = [
            self._result(f"https://www.youtube.com/watch?v=old{i:08d}", 10_100_000 - i * 1000, f"Old Song {i}")
            for i in range(1, 5)
        ] + [
            self._result("https://www.youtube.com/watch?v=old00000025", 10_095_000, "Old Song 25")
        ] + [
            self._result(f"https://www.youtube.com/watch?v=old{i:08d}", 10_090_000 - i * 1000, f"Old Song {i}")
            for i in range(5, 20)
        ]
        encoded = self._run_chart(results, limit=20)
        self.assertEqual(encoded["5"]["rank_change"], "↑20")
        self.assertEqual(encoded["5"]["entry_type"], "highest_jump")

    def test_chart_run_preserves_new_entry_at_bottom_slot_of_same_size_chart(self):
        self._write_prior_csv(self.charts_dir / "kpop_alltime.csv", 5)
        results = [
            self._result(f"https://www.youtube.com/watch?v=old{i:08d}", 10_100_000 - i * 1000, f"Old Song {i}")
            for i in range(1, 5)
        ] + [
            self._result("https://www.youtube.com/watch?v=new00000005", 5_000_000, "New Song 5")
        ]
        encoded = self._run_chart(results)
        self.assertEqual(encoded["5"]["entry_type"], "new_entry")


class PipelineActChartEncodeTest(unittest.TestCase):
    ACT_DEFINITION = {"name": "gen_acts", "genre": "kpop", "metric": "cumulative", "limit": 20, "ranked": True,
                      "entity": "act", "style": "style_gen_acts.json", "views_delta_days": 30}

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.charts_dir = root / "charts"
        self.charts_dir.mkdir()
        self.clips_dir = root / "clips"
        self.clips_dir.mkdir()

    def _run(self, results=None, *, definition=None, chart_name="gen_acts", **run_kwargs):
        encoded = {}

        def fake_encode(style, raw_clip, **kwargs):
            encoded[kwargs["rank"]] = dict(kwargs)
            return f"seg_{kwargs['rank']}.mp4"

        with contextlib.ExitStack() as stack:
            if definition is not None:
                stack.enter_context(mock.patch("charts.load_definition", return_value=definition))
            stack.enter_context(mock.patch.object(pipeline.config, "CHARTS_DIR", self.charts_dir))
            stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
            stack.enter_context(mock.patch.object(pipeline, "load_style", return_value={
                "canvas": {"width": 1920, "height": 1080, "fps": 30},
                "transition": {"duration": 0.6},
            }))
            stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", return_value=(60.0, 75.0)))
            self.download = stack.enter_context(mock.patch.object(pipeline, "download_song", return_value="raw.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            stack.enter_context(mock.patch.object(pipeline, "encode_transition", return_value="trans.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            stack.enter_context(mock.patch("render.thumbnail.generate_chart_thumbnail"))
            stack.enter_context(mock.patch("charts.compute_chart", return_value=results or []))
            stack.enter_context(mock.patch("shared.title_cleaner.clean_titles", side_effect=lambda songs: songs))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    chart_name=None if "csv_file" in run_kwargs else chart_name,
                    download_workers=1, encode_workers=1, **run_kwargs,
                )
        return encoded

    @staticmethod
    def _act_result(rank, act, title, debut_year, releases, views):
        return {"url": f"https://www.youtube.com/watch?v=act{rank:08d}", "title": title, "uploader": act,
                "views": views, "release_year": 2019, "release_date": "2019.02.12", "years_on_chart": 1,
                "act": act, "act_type": "girl_group", "releases": releases, "debut_year": debut_year}

    def test_act_rows_encode_with_the_act_mapping(self):
        encoded = self._run([
            self._act_result(1, "ITZY", "WANNABE", 2019, 12, 5_000_000),
            self._act_result(2, "Dreamcatcher", "MAISON", None, 30, 4_000_000),
        ], definition=self.ACT_DEFINITION)
        self.assertEqual(encoded["1"]["act"],
                         {"name": "ITZY", "featured_title": "WANNABE", "debut_year": 2019, "songs": 12})
        self.assertEqual(encoded["2"]["act"],
                         {"name": "Dreamcatcher", "featured_title": "MAISON", "debut_year": None, "songs": 30})
        self.assertEqual((encoded["1"]["artist"], encoded["1"]["views"]), ("ITZY", 5_000_000))

    def test_offline_act_reload_keeps_the_debut_year_and_act_total_views(self):
        csv_path = self.charts_dir / "gen_acts.csv"
        csv_path.write_text(
            "rank,title,artist,url,peak,is_new_entry,start,end,years_on_chart,release_date,last_views,last_rank,"
            "views_baseline,views_baseline_at,title_cleaned,act,releases,debut_year\n"
            "1,WANNABE,ITZY,u1,1,false,00:01:00,00:01:15,1,2019.02.12,5000000,1,4000000,2026-12-01,true,ITZY,12,2019\n"
            "2,MAISON,Dreamcatcher,u2,2,false,00:01:00,00:01:15,1,2022.04.12,4000000,2,3000000,2026-12-01,true,"
            "Dreamcatcher,30,\n",
            encoding="utf-8",
        )
        encoded = self._run(definition=self.ACT_DEFINITION, csv_file=str(csv_path))
        self.assertEqual(encoded["1"]["act"],
                         {"name": "ITZY", "featured_title": "WANNABE", "debut_year": 2019, "songs": 12})
        self.assertIsNone(encoded["2"]["act"]["debut_year"])
        self.assertEqual(encoded["1"]["views"], 5_000_000)

    def test_offline_csv_row_views_label_and_views_reach_the_encode(self):
        csv_path = self.clips_dir.parent / "one_off.csv"
        csv_path.write_text(
            "rank,title,artist,url,peak,is_new_entry,start,end,years_on_chart,release_date,last_views,last_rank,"
            "views_baseline,views_baseline_at,title_cleaned,views_label\n"
            "1,How You Like That,BLACKPINK,u1,,false,00:01:00,00:01:15,1,2020.06.26,2075887260,,,,,PERF VIEWS:\n"
            "2,LILAC,IU,u2,,false,00:01:00,00:01:15,1,2021.03.25,153650855,,,,,AUDIO VIEWS:\n"
            "3,Plain Song,Artist,u3,,false,00:01:00,00:01:15,1,2021.03.25,100,,,,,\n",
            encoding="utf-8",
        )
        encoded = self._run(csv_file=str(csv_path), offline=True)
        self.assertEqual((encoded["1"]["views_label"], encoded["1"]["views"]), ("PERF VIEWS:", 2_075_887_260))
        self.assertEqual((encoded["2"]["views_label"], encoded["2"]["views"]), ("AUDIO VIEWS:", 153_650_855))
        self.assertNotIn("views_label", encoded["3"])

    def test_song_rows_encode_without_an_act(self):
        encoded = self._run([
            {"url": "https://www.youtube.com/watch?v=song0000001", "title": "Song", "uploader": "Artist",
             "views": 1_000_000, "release_year": 2024, "release_date": "2024.01.01", "years_on_chart": 2},
        ], chart_name="kpop_alltime")
        self.assertIsNone(encoded["1"]["act"])

    def test_yearly_act_chart_stays_gated_until_its_template_exists(self):
        import charts
        self.assertFalse(charts.resolve_style_path("style_acts.json", default_style=pipeline.STYLE_FILE).is_file())
        result = self._act_result(1, "ITZY", "WANNABE", 2019, 12, 5_000_000)
        with self.assertRaisesRegex(ValueError, "style_acts.json"):
            self._run([result], chart_name="kpop_girl_group_acts_of_year", release_year=2026)
        self.download.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class LineupFaultsTest(unittest.TestCase):
    @staticmethod
    def _song(rank, vid, chart_year="", year_rank=""):
        return {
            "rank": str(rank), "url": f"https://www.youtube.com/watch?v={vid}",
            "title": f"Song {vid}", "artist": "Artist", "chart_year": chart_year, "year_rank": year_rank,
        }

    def setUp(self):
        self.intended = [self._song(3, "a"), self._song(2, "b"), self._song(1, "c")]

    def test_complete_lineup_in_order_has_no_faults(self):
        self.assertEqual(pipeline._lineup_faults(self.intended, [dict(s) for s in self.intended], {}), [])

    def test_omission_names_the_entry_and_its_reason(self):
        faults = pipeline._lineup_faults(self.intended, [self.intended[0], self.intended[2]], {"2": "Private video"})
        self.assertEqual(faults, ["rank 2 Song b by Artist: Private video"])

    def test_swap_at_equal_count_is_out_of_order(self):
        faults = pipeline._lineup_faults(self.intended, [self.intended[1], self.intended[0], self.intended[2]], {})
        self.assertEqual(faults, ["rank 2 Song b by Artist: plays in slot 1, out of order"])

    def test_substitution_at_equal_count_names_missing_and_unexpected_entries(self):
        assembled = [self.intended[0], self._song(2, "x"), self.intended[2]]
        faults = pipeline._lineup_faults(self.intended, assembled, {})
        self.assertEqual(faults, [
            "rank 2 Song b by Artist: not assembled",
            "rank 2 Song x by Artist: not in the intended lineup",
        ])

    def test_duplicate_at_equal_count_names_the_repeated_video(self):
        assembled = [self.intended[0], self._song(2, "a"), self.intended[2]]
        faults = pipeline._lineup_faults(self.intended, assembled, {})
        self.assertIn("rank 2 Song b by Artist: not assembled", faults)
        self.assertIn("rank 3 Song a by Artist: video appears 2 times", faults)
        self.assertIn("rank 2 Song a by Artist: video appears 2 times", faults)

    def test_year_marathon_slot_includes_chart_year_and_year_rank(self):
        intended = [self._song(2, "a", "2007", "1"), self._song(1, "b", "2008", "1")]
        assembled = [intended[0], self._song(1, "b", "2008", "2")]
        faults = pipeline._lineup_faults(intended, assembled, {})
        self.assertEqual(faults, [
            "rank 1 (2008 #1) Song b by Artist: not assembled",
            "rank 1 (2008 #2) Song b by Artist: not in the intended lineup",
        ])
