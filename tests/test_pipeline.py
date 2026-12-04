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
            stack.enter_context(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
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
        pick_mock.assert_called_once_with(f"https://www.youtube.com/watch?v={bad_id}")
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

        pick_mock.assert_called_once_with(f"https://www.youtube.com/watch?v={bad_id}")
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
            stack.enter_context(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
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
            stack.enter_context(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            pick_mock = stack.enter_context(mock.patch.object(
                pipeline, "pick_clip", side_effect=[(60.0, 75.0), (95.0, 110.0)],
            ))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            concat_mock = stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            with contextlib.redirect_stdout(io.StringIO()):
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
            stack.enter_context(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "pick_clip", side_effect=one_arg_pick))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            with contextlib.redirect_stdout(io.StringIO()):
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
            stack.enter_context(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
            pick_mock = stack.enter_context(mock.patch.object(
                pipeline, "pick_clip", side_effect=[(70.0, 85.0), (100.0, 115.0)],
            ))
            stack.enter_context(mock.patch.object(pipeline, "download_song", side_effect=fake_download))
            encode_mock = stack.enter_context(mock.patch.object(pipeline, "encode_song", return_value="seg_1.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "concatenate_clips"))
            stack.enter_context(mock.patch.object(pipeline, "save_run_state"))
            with contextlib.redirect_stdout(io.StringIO()):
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
            stack.enter_context(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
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
            stack.enter_context(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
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
            stack.enter_context(mock.patch.object(pipeline, "detect_hw_encoder", return_value=None))
            stack.enter_context(mock.patch.object(pipeline, "cached_clip", return_value="dummy/nonexistent_1080p.mp4"))
            stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
            val_spy = stack.enter_context(mock.patch.object(pipeline.song_section, "is_valid_song_clip"))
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


if __name__ == "__main__":
    unittest.main()
