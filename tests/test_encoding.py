"""
Guards encoding's ffprobe memo.

The hazard the cache has to avoid is specific: download_song probes to
decide whether an attempt produced a usable file, and its retry rewrites
that same path. Caching that probe would make a retry read back the failed
attempt's answer. So the memo must only ever hold durations for files that
are final.

No test here spawns ffprobe - _probe_duration is always patched.
"""

import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock
import subprocess
import tempfile

from . import context  # noqa: F401  (puts src/ on sys.path)

from render import encoding
from .test_audio_seams import _HAS_FFMPEG, _count_video_frames, _decode_mono_pcm, _find_level_dips


class CachedDurationTest(unittest.TestCase):
    def setUp(self):
        encoding._duration_cache.clear()
        self.addCleanup(encoding._duration_cache.clear)

    def test_probes_once_and_reuses_the_result(self):
        with mock.patch.object(encoding, "_probe_duration", return_value=12.5) as probe:
            self.assertEqual(encoding._cached_duration("clip.mp4"), 12.5)
            self.assertEqual(encoding._cached_duration("clip.mp4"), 12.5)
            self.assertEqual(encoding._cached_duration("clip.mp4"), 12.5)
        self.assertEqual(probe.call_count, 1)

    def test_distinct_paths_are_cached_separately(self):
        with mock.patch.object(encoding, "_probe_duration", side_effect=[1.0, 2.0]):
            self.assertEqual(encoding._cached_duration("a.mp4"), 1.0)
            self.assertEqual(encoding._cached_duration("b.mp4"), 2.0)
        self.assertEqual(encoding._cached_duration("a.mp4"), 1.0)

    def test_failed_probe_is_not_cached(self):
        """
        An unreadable file must stay retryable - caching None would turn a
        transient probe failure into a permanent one for that path.
        """
        with mock.patch.object(encoding, "_probe_duration", side_effect=[None, 9.0]) as probe:
            self.assertIsNone(encoding._cached_duration("clip.mp4"))
            self.assertEqual(encoding._cached_duration("clip.mp4"), 9.0)
        self.assertEqual(probe.call_count, 2)


class DownloadProbeInteractionTest(unittest.TestCase):
    """download_song probes uncached, and seeds the memo only on success."""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", directory))
        stack.enter_context(mock.patch.object(encoding.ytdlp_throttle, "_backoff_interval", 0))
        encoding._duration_cache.clear()
        self.addCleanup(encoding._duration_cache.clear)
        # download_song commits + ensure_raw_quality after the ladder;
        # keep these tests focused on the first fetch / silence shift.
        self._ensure = mock.patch.object(
            encoding, "ensure_raw_quality",
            side_effect=lambda rank, url, start, end, raw_clip, min_height=None: raw_clip,
        )
        self._ensure.start()
        self.addCleanup(self._ensure.stop)
        self._commit = mock.patch.object(
            encoding, "commit_raw_clip",
            side_effect=lambda src, video_id: src,
        )
        self._commit.start()
        self.addCleanup(self._commit.stop)

    @staticmethod
    def _completed(returncode):
        """
        A fresh result per call, deliberately: _attempt mutates returncode
        in place on a failed postcheck, so a shared mock would leak attempt
        one's failure into the retry.
        """
        def _make(*args, **kwargs):
            result = mock.Mock()
            result.returncode = returncode
            result.stdout = ""
            result.stderr = ""
            return result
        return _make

    def test_successful_download_seeds_the_cache(self):
        with mock.patch.object(encoding.subprocess, "run", side_effect=self._completed(0)), \
             mock.patch.object(encoding, "_probe_duration", return_value=15.0) as probe, \
             mock.patch.object(encoding, "_audio_covers_clip", return_value=True), \
             mock.patch.object(encoding.ytdlp_throttle, "throttle"), \
             mock.patch.object(encoding, "_leading_silence_duration", return_value=0.0), \
             mock.patch.object(encoding, "_trailing_silence_duration", return_value=0.0):
            raw = encoding.download_song(1, "https://example.com/watch?v=aaaaaaaaaaa")

        self.assertEqual(raw, encoding.cached_clip_path("https://example.com/watch?v=aaaaaaaaaaa"))
        self.assertEqual(encoding._duration_cache[raw], 15.0)
        self.assertEqual(probe.call_count, 1)
        # Downstream consumers now get it for free.
        with mock.patch.object(encoding, "_probe_duration", side_effect=AssertionError("re-probed")):
            self.assertEqual(encoding._cached_duration(raw), 15.0)

    def test_retry_after_unreadable_download_is_not_poisoned_by_the_first_attempt(self):
        """
        The regression this cache could most easily introduce: attempt 1
        yields an unreadable file, the fallback client re-downloads the same
        path successfully, and the final duration must be the retry's.
        """
        with mock.patch.object(encoding.subprocess, "run", side_effect=self._completed(0)), \
             mock.patch.object(encoding, "_probe_duration", side_effect=[None, 15.0]) as probe, \
             mock.patch.object(encoding, "_audio_covers_clip", return_value=True), \
             mock.patch.object(encoding.ytdlp_throttle, "throttle"), \
             mock.patch.object(encoding, "_leading_silence_duration", return_value=0.0), \
             mock.patch.object(encoding, "_trailing_silence_duration", return_value=0.0):
            raw = encoding.download_song(2, "https://example.com/watch?v=bbbbbbbbbbb")

        self.assertEqual(probe.call_count, 2)
        self.assertEqual(encoding._duration_cache[raw], 15.0)

    def test_download_failing_both_attempts_caches_nothing(self):
        with mock.patch.object(encoding.subprocess, "run", side_effect=self._completed(1)), \
             mock.patch.object(encoding, "_probe_duration", return_value=None), \
             mock.patch.object(encoding.ytdlp_throttle, "throttle"), \
             mock.patch.object(encoding, "cookie_args", return_value=["--cookies", "cookies.txt"]):
            with self.assertRaises(RuntimeError):
                encoding.download_song(3, "https://example.com/watch?v=ccccccccccc")

        self.assertEqual(encoding._duration_cache, {})

    def test_failed_silence_shift_does_not_clobber_the_original_raw(self):
        """
        A failed leading-silence re-download must write to a temporary path
        and leave the original raw clip and its cached duration intact, so
        encoding still has a valid input file.
        """
        url = "https://example.com/watch?v=7C2z4GqqS5E"
        raw = encoding.cached_clip_path(url)
        written = []

        def _run(argv, **kwargs):
            # argv is the full ytdlp_cmd list; -o is followed by the dest path.
            out = argv[argv.index("-o") + 1]
            written.append(out)
            result = mock.Mock()
            # First call (canonical raw) succeeds; shift-to-tmp fails.
            result.returncode = 0 if out == raw else 1
            result.stderr = ""
            return result

        with mock.patch.object(encoding.subprocess, "run", side_effect=_run), \
             mock.patch.object(encoding, "_probe_duration", return_value=20.0), \
             mock.patch.object(encoding, "_audio_covers_clip", return_value=True), \
             mock.patch.object(encoding.ytdlp_throttle, "throttle"), \
             mock.patch.object(encoding, "_leading_silence_duration", return_value=0.9), \
             mock.patch.object(encoding, "_trailing_silence_duration", return_value=0.0), \
             mock.patch.object(encoding.os, "replace") as replace, \
             mock.patch.object(encoding.os.path, "exists", return_value=False), \
             mock.patch.object(encoding.os, "remove"):
            out = encoding.download_song(16, url, start="18.10", end="38.10")

        self.assertEqual(out, raw)
        self.assertEqual(written[0], raw)
        self.assertTrue(written[1].endswith(".shift.tmp.mp4"))
        replace.assert_not_called()
        # Original duration memo must still be the successful first download's.
        self.assertEqual(encoding._duration_cache[raw], 20.0)

    def test_terminal_and_rate_limit_errors_stop_after_one_attempt(self):
        for reason in ("Private video", "HTTP Error 429: Too Many Requests"):
            with self.subTest(reason=reason), \
                 mock.patch.object(encoding, "_download_section", return_value=mock.Mock(
                     returncode=1, stderr=f"ERROR: [youtube] ddddddddddd: {reason}",
                 )) as download, \
                 mock.patch.object(encoding, "download_fallback_clients", return_value=["android"]):
                with self.assertRaisesRegex(RuntimeError, reason):
                    encoding.download_song(4, "https://youtu.be/ddddddddddd")
                download.assert_called_once()

    def test_download_section_prefers_hls_before_resolution_and_container(self):
        calls = []

        def _capture(argv, **kwargs):
            calls.append(list(argv))
            return self._completed(0)()

        with mock.patch.object(encoding.subprocess, "run", side_effect=_capture), \
             mock.patch.object(encoding, "_probe_duration", return_value=15.0), \
             mock.patch.object(encoding, "_audio_covers_clip", return_value=True), \
             mock.patch.object(encoding.ytdlp_throttle, "throttle"), \
             mock.patch.object(encoding, "_leading_silence_duration", return_value=0.0), \
             mock.patch.object(encoding, "_trailing_silence_duration", return_value=0.0):
            encoding.download_song(1, "https://example.com/watch?v=aaaaaaaaaaa")

        self.assertEqual(len(calls), 1)
        argv = calls[0]
        self.assertIn("-S", argv)
        self.assertEqual(argv[argv.index("-S") + 1], "proto:m3u8,res:2160,ext:mp4:m4a")

    def test_fallback_walks_clients_then_cookies(self):
        """
        Default -> web_embedded -> cookies.
        """
        from shared.ytdlp_throttle import DOWNLOAD_FALLBACK_CLIENTS
        import sys

        clients = list(DOWNLOAD_FALLBACK_CLIENTS)
        calls = []
        timeouts = []

        def _capture(*args, **kwargs):
            calls.append(list(args[0]))
            timeouts.append(kwargs.get("timeout"))
            return self._completed(1)()

        with mock.patch.object(encoding.subprocess, "run", side_effect=_capture), \
             mock.patch.object(encoding, "_probe_duration", return_value=None), \
             mock.patch.object(encoding, "cookie_args", return_value=["--cookies", "cookies.txt"]), \
             mock.patch.object(encoding.ytdlp_throttle, "throttle"), \
             mock.patch.object(encoding, "download_fallback_clients", return_value=clients):
            with self.assertRaises(RuntimeError):
                encoding.download_song(4, "https://example.com/watch?v=ddddddddddd")

        # default + each fallback client + cookies
        self.assertEqual(len(calls), 1 + len(clients) + 1)
        client_args = []
        for argv in calls[1:-1]:
            self.assertIn("player_client=", " ".join(argv))
            for tok in argv:
                if tok.startswith("youtube:player_client="):
                    client_args.append(tok.split("=", 1)[1])
                    break
        self.assertEqual(client_args, clients)
        self.assertEqual(clients, ["web_embedded"])
        self.assertIn("--cookies", calls[-1])
        self.assertEqual(calls[0][:3], [sys.executable, "-m", "yt_dlp"])
        self.assertEqual(calls[0][3:7], ["--js-runtimes", "deno", "--js-runtimes", "node"])
        self.assertNotIn("--remote-components", calls[0])
        self.assertTrue(all(t == encoding.DOWNLOAD_ATTEMPT_TIMEOUT for t in timeouts))

    def test_default_download_below_min_height_skips_duplicate_upgrade_pass(self):
        self._ensure.stop()
        self._commit.stop()
        named_1080 = encoding.raw_named_path("1080vid1080", 1080)
        with mock.patch.object(encoding, "_download_section", return_value=self._completed(0)()) as download, \
             mock.patch.object(encoding, "_leading_silence_duration", return_value=0.0), \
             mock.patch.object(encoding, "_cached_duration", return_value=15.0), \
             mock.patch.object(encoding, "_trailing_silence_duration", return_value=0.0), \
             mock.patch.object(encoding, "commit_raw_clip", return_value=named_1080), \
             mock.patch.object(encoding, "ensure_raw_quality") as upgrade:
            out = encoding.download_song(
                5, "https://example.com/watch?v=1080vid1080",
                start="10.00", end="25.00", min_height=1440,
            )

        self.assertEqual(out, named_1080)
        download.assert_called_once()
        upgrade.assert_not_called()
        with mock.patch.object(encoding, "probe_height", return_value=1080), \
             mock.patch.object(encoding, "_download_section") as cached_download:
            encoding.ensure_raw_quality(
                5, "https://example.com/watch?v=1080vid1080",
                "10.00", "25.00", named_1080, min_height=1440,
            )
        cached_download.assert_not_called()

    def test_attempt_timeout_advances_to_the_next_fallback(self):
        """A hung first attempt must not block the ladder - TimeoutExpired → next client."""
        calls = []

        def _side_effect(argv, **kwargs):
            calls.append(list(argv))
            if len(calls) == 1:
                raise subprocess.TimeoutExpired(cmd=argv, timeout=kwargs.get("timeout", 60))
            return self._completed(0)()

        with mock.patch.object(encoding.subprocess, "run", side_effect=_side_effect), \
             mock.patch.object(encoding, "_probe_duration", return_value=15.0), \
             mock.patch.object(encoding, "_audio_covers_clip", return_value=True), \
             mock.patch.object(encoding.ytdlp_throttle, "throttle"), \
             mock.patch.object(encoding, "_leading_silence_duration", return_value=0.0), \
             mock.patch.object(encoding, "_trailing_silence_duration", return_value=0.0), \
             mock.patch.object(encoding, "download_fallback_clients", return_value=["android"]):
            raw = encoding.download_song(6, "https://example.com/watch?v=fffffffffff")

        self.assertEqual(len(calls), 2)
        self.assertTrue(any("player_client=android" in tok for tok in calls[1]))
        self.assertEqual(encoding._duration_cache[raw], 15.0)


class RawClipCacheTest(unittest.TestCase):
    """
    Guards the raw-clip cache keying: by video ID (stable across runs),
    not by rank/title (which shift as the chart re-ranks) - see
    RAW_CACHE_DIR and pipeline.py's _download. Final files are
    `{id}_{height}p.mp4`; staging uses `{id}.download.tmp.mp4`.
    """

    def test_staging_path_is_keyed_by_video_id_not_rank_or_title(self):
        url = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
        self.assertEqual(
            encoding.cached_clip_path(url),
            f"{encoding.RAW_CACHE_DIR}/aaaaaaaaaaa.download.tmp.mp4",
        )
        self.assertEqual(
            encoding.raw_named_path("aaaaaaaaaaa", 1080),
            f"{encoding.RAW_CACHE_DIR}/aaaaaaaaaaa_1080p.mp4",
        )

    def test_same_video_different_urls_share_one_cache_path(self):
        watch_url = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
        short_url = "https://youtu.be/aaaaaaaaaaa"
        self.assertEqual(encoding.cached_clip_path(watch_url), encoding.cached_clip_path(short_url))

    def test_cached_clip_is_none_when_nothing_is_downloaded_yet(self):
        with mock.patch.object(encoding.os.path, "isdir", return_value=False):
            self.assertIsNone(encoding.cached_clip("https://www.youtube.com/watch?v=aaaaaaaaaaa"))

    def test_cached_clip_returns_the_tallest_named_file(self):
        url = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
        named = encoding.raw_named_path("aaaaaaaaaaa", 1080)
        with mock.patch.object(encoding, "list_raw_candidates", return_value=[named]), \
             mock.patch.object(encoding, "_cached_duration", return_value=15.0), \
             mock.patch.object(encoding, "_audio_covers_clip", return_value=True), \
             mock.patch.object(encoding, "probe_height", return_value=1080), \
             mock.patch.object(encoding, "height_from_raw_path", return_value=1080):
            self.assertEqual(encoding.cached_clip(url), named)

    def test_cached_clip_migrates_legacy_to_height_name(self):
        url = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
        legacy = encoding.legacy_raw_path("aaaaaaaaaaa")
        named = encoding.raw_named_path("aaaaaaaaaaa", 720)
        with mock.patch.object(encoding, "list_raw_candidates", return_value=[legacy]), \
             mock.patch.object(encoding, "_cached_duration", return_value=15.0), \
             mock.patch.object(encoding, "_audio_covers_clip", return_value=True), \
             mock.patch.object(encoding, "probe_height", return_value=720), \
             mock.patch.object(encoding, "commit_raw_clip", return_value=named) as commit:
            self.assertEqual(encoding.cached_clip(url), named)
            commit.assert_called_once_with(legacy, "aaaaaaaaaaa")

    def test_cached_clip_is_none_when_the_file_is_corrupt(self):
        """A stale/corrupt cache entry (e.g. an interrupted prior run) must
        not be trusted just because it exists - see cached_clip's docstring."""
        url = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
        named = encoding.raw_named_path("aaaaaaaaaaa", 360)
        with mock.patch.object(encoding, "list_raw_candidates", return_value=[named]), \
             mock.patch.object(encoding, "_cached_duration", return_value=None):
            self.assertIsNone(encoding.cached_clip(url))

    def test_cached_clip_accepts_20s_file_whose_audio_covers_15s_window(self):
        url = "https://www.youtube.com/watch?v=bbbbbbbbbbb"
        named = encoding.raw_named_path("bbbbbbbbbbb", 1080)
        with mock.patch.object(encoding, "list_raw_candidates", return_value=[named]), \
             mock.patch.object(encoding, "_cached_duration", return_value=20.0), \
             mock.patch.object(encoding, "_probe_audio_duration", return_value=17.0), \
             mock.patch.object(encoding, "probe_height", return_value=1080):
            self.assertEqual(encoding.cached_clip(url), named)

    def test_download_song_removes_staging_file_on_failure(self):
        import os

        url = "https://www.youtube.com/watch?v=stg12345678"
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(encoding, "RAW_CACHE_DIR", tmpdir):
                staging = encoding.raw_staging_path("stg12345678")

                def fail_after_writing(u, dest, ws, we, extra_args, *, seed_duration_for=None):
                    with open(dest, "wb") as f:
                        f.write(b"broken")
                    return subprocess.CompletedProcess([], 1, "", "(postcheck) audio mismatch")

                with mock.patch.object(encoding, "_download_section", side_effect=fail_after_writing), \
                     mock.patch.object(encoding, "download_fallback_clients", return_value=[]), \
                     mock.patch.object(encoding, "cookie_args", return_value=[]):
                    with self.assertRaises(RuntimeError):
                        encoding.download_song(1, url, start="60.00", end="75.00")

                self.assertFalse(os.path.exists(staging))

    def test_remove_raw_variant_cleans_up_partial_and_fragment_sidecars(self):
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(encoding, "RAW_CACHE_DIR", tmpdir):
                vid = "prt12345678"
                staging = encoding.raw_staging_path(vid)
                sidecars = [
                    staging,
                    f"{staging}.window",
                    f"{staging}.part",
                    f"{staging}.ytdl",
                    f"{staging}.part-Frag1",
                ]
                keep_window = encoding.raw_window_path_for_id(vid)
                keep_quality = os.path.join(tmpdir, f"{vid}.quality.json")
                for p in (*sidecars, keep_window, keep_quality):
                    with open(p, "wb") as f:
                        f.write(b"x")

                encoding._remove_raw_variant(staging)

                for p in sidecars:
                    self.assertFalse(os.path.exists(p), f"leftover file not removed: {p}")
                self.assertTrue(os.path.exists(keep_window))
                self.assertTrue(os.path.exists(keep_quality))


class RawWindowSidecarTest(unittest.TestCase):
    def test_write_and_read_round_trip(self):
        raw = encoding.raw_named_path("fakevid", 1080)
        written = {}

        class _FakeFile:
            def __init__(self, buf):
                self._buf = buf
            def write(self, data):
                self._buf.append(data)
            def read(self):
                return "".join(self._buf)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def fake_open(path, mode="r", encoding=None):
            if "w" in mode:
                written[path] = []
                return _FakeFile(written[path])
            return _FakeFile(written[path])

        with mock.patch.object(encoding, "open", fake_open), \
             mock.patch.object(encoding.os, "makedirs"), \
             mock.patch.object(encoding.os.path, "exists", side_effect=lambda p: p in written):
            encoding.write_raw_window(raw, "12.50", "32.50")
            self.assertEqual(
                encoding.raw_window_path(raw),
                f"{encoding.RAW_CACHE_DIR}/fakevid.window",
            )
            self.assertEqual(encoding.read_raw_window(raw), ("12.50", "32.50"))


class EnsureRawQualityTest(unittest.TestCase):
    def setUp(self):
        encoding._duration_cache.clear()
        self.addCleanup(encoding._duration_cache.clear)
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", directory))
        self.video_id = "ggggggggggg"
        self.url = f"https://example.com/watch?v={self.video_id}"
        self.raw = encoding.raw_named_path(self.video_id, 360)

    def test_skips_upgrade_when_already_tall_enough(self):
        tall = encoding.raw_named_path(self.video_id, 1440)
        with mock.patch.object(encoding, "write_raw_window") as write_win, \
             mock.patch.object(encoding, "probe_height", return_value=1440), \
             mock.patch.object(encoding, "_download_section") as download, \
             mock.patch.object(encoding, "commit_raw_clip") as commit:
            out = encoding.ensure_raw_quality(
                1, self.url, "10.00", "30.00", tall, min_height=1440,
            )
        self.assertEqual(out, tall)
        write_win.assert_called_once_with(tall, "10.00", "30.00")
        download.assert_not_called()
        commit.assert_not_called()

    def test_upgrades_via_quality_upgrade_clients(self):
        """Low-res cache entry upgrades through quality_upgrade_clients."""
        clients_seen = []
        upgraded = encoding.raw_named_path(self.video_id, 1080)

        def probe(path):
            return 1080 if path.endswith(".upgrade.tmp.mp4") else 360

        def download(url, dest, start, end, extra_args, seed_duration_for=None):
            for tok in extra_args:
                if tok.startswith("youtube:player_client="):
                    clients_seen.append(tok.split("=", 1)[1])
            result = mock.Mock()
            result.returncode = 0 if any(
                t.startswith("youtube:player_client=") for t in extra_args
            ) else 1
            result.stderr = ""
            return result

        with mock.patch.object(encoding, "write_raw_window"), \
             mock.patch.object(encoding, "probe_height", side_effect=probe), \
             mock.patch.object(encoding, "_download_section", side_effect=download), \
             mock.patch.object(encoding, "quality_upgrade_clients",
                               return_value=["mweb", "web_embedded"]), \
             mock.patch.object(encoding, "commit_raw_clip", return_value=upgraded) as commit, \
             mock.patch.object(encoding.os.path, "exists", return_value=False), \
             mock.patch.object(encoding.os, "remove"):
            out = encoding.ensure_raw_quality(
                7, self.url, "10.00", "30.00", self.raw, min_height=1080,
            )

        self.assertEqual(out, upgraded)
        self.assertEqual(clients_seen, ["mweb"])
        commit.assert_called()

    def test_warm_cache_skips_upgrade_at_known_source_height(self):
        with mock.patch.object(encoding, "write_raw_window"), \
             mock.patch.object(encoding, "probe_height", return_value=360), \
             mock.patch.object(encoding, "_download_section",
                               return_value=mock.Mock(returncode=0, stderr="")) as download, \
             mock.patch.object(encoding, "quality_upgrade_clients", return_value=["mweb"]):
            raw = encoding.raw_named_path(self.video_id, 360)
            self.assertEqual(encoding.ensure_raw_quality(8, self.url, 10, 30, raw, 1440), raw)
            download.assert_called()
            download.reset_mock()
            self.assertEqual(encoding.ensure_raw_quality(8, self.url, 10, 30, raw, 1440), raw)
            download.assert_not_called()

    def test_bot_walled_pass_does_not_record_source_height(self):
        wall = mock.Mock(returncode=1, stderr="ERROR: [youtube] x: Sign in to confirm you're not a bot")
        with mock.patch.object(encoding, "write_raw_window"), \
             mock.patch.object(encoding, "probe_height", return_value=360), \
             mock.patch.object(encoding, "_download_section", return_value=wall) as download, \
             mock.patch.object(encoding, "quality_upgrade_clients", return_value=["mweb"]), \
             mock.patch.object(encoding, "cookie_args", return_value=[]):
            raw = encoding.raw_named_path(self.video_id, 360)
            encoding.ensure_raw_quality(8, self.url, 10, 30, raw, 1440)
            download.reset_mock()
            encoding.ensure_raw_quality(8, self.url, 10, 30, raw, 1440)
            download.assert_called()

    def test_rate_limited_pass_does_not_record_source_height(self):
        low = mock.Mock(returncode=0, stderr="")
        limited = mock.Mock(returncode=1, stderr="ERROR: HTTP Error 429: Too Many Requests")
        with mock.patch.object(encoding, "write_raw_window"), \
             mock.patch.object(encoding, "probe_height", return_value=360), \
             mock.patch.object(encoding, "_download_section", side_effect=[low, limited]) as download, \
             mock.patch.object(encoding, "quality_upgrade_clients", return_value=["mweb"]), \
             mock.patch.object(encoding, "cookie_args", return_value=[]):
            raw = encoding.raw_named_path(self.video_id, 360)
            encoding.ensure_raw_quality(8, self.url, 10, 30, raw, 1440)
            download.reset_mock(side_effect=True)
            download.return_value = low
            encoding.ensure_raw_quality(8, self.url, 10, 30, raw, 1440)
            download.assert_called()

    def test_skips_web_embedded_when_cached_clip_is_already_1080p(self):
        raw_1080 = encoding.raw_named_path(self.video_id, 1080)
        clients_seen = []

        def download(url, dest, start, end, extra_args, seed_duration_for=None):
            clients_seen.append(list(extra_args))
            return mock.Mock(returncode=0, stderr="")

        with mock.patch.object(encoding, "write_raw_window"), \
             mock.patch.object(encoding, "probe_height", return_value=1080), \
             mock.patch.object(encoding, "_download_section", side_effect=download), \
             mock.patch.object(encoding, "quality_upgrade_clients", return_value=["web_embedded"]), \
             mock.patch.object(encoding, "cookie_args", return_value=[]):
            encoding.ensure_raw_quality(8, self.url, "10.00", "30.00", raw_1080, min_height=1440)

        self.assertEqual(clients_seen, [[]])

    def test_keeps_original_when_upgrade_attempts_fail(self):
        with mock.patch.object(encoding, "write_raw_window"), \
             mock.patch.object(encoding, "probe_height", return_value=360), \
             mock.patch.object(encoding, "_download_section") as download, \
             mock.patch.object(encoding, "quality_upgrade_clients", return_value=["mweb"]), \
             mock.patch.object(encoding, "cookie_args", return_value=["--cookies", "c.txt"]), \
             mock.patch.object(encoding, "commit_raw_clip") as commit, \
             mock.patch.object(encoding.os.path, "exists", return_value=False), \
             mock.patch.object(encoding.os, "remove"):
            download.return_value = mock.Mock(returncode=1, stderr="")
            out = encoding.ensure_raw_quality(
                8, self.url, "10.00", "30.00", self.raw, min_height=1080,
            )

        self.assertEqual(out, self.raw)
        self.assertEqual(download.call_count, 3)
        commit.assert_not_called()

    def test_keeps_valid_cached_clip_when_taller_upgrade_fails_song_section(self):
        import os
        import shutil
        from tests.test_song_section import _tone_segment, _write_mp4_from_samples

        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is required")

        vid = "upg12345678"
        url = f"https://www.youtube.com/watch?v={vid}"
        with tempfile.TemporaryDirectory() as tmpdir:
            good_180 = _write_mp4_from_samples(
                _tone_segment(15.0, -10.0),
                os.path.join(tmpdir, f"{vid}_180p.mp4"),
            )
            self.addCleanup(encoding._forget_duration, good_180)

            def fake_dl(u, dest, ws, we, extra_args, *, seed_duration_for=None):
                _write_mp4_from_samples(_tone_segment(15.0, -25.0), dest)
                return subprocess.CompletedProcess([], 0, "", "")

            def fake_height(path):
                return 360 if "upgrade.tmp" in path else 180

            with mock.patch.object(encoding, "RAW_CACHE_DIR", tmpdir), \
                 mock.patch.object(encoding, "_download_section", side_effect=fake_dl), \
                 mock.patch.object(encoding, "probe_height", side_effect=fake_height), \
                 mock.patch.object(encoding, "quality_upgrade_clients", return_value=[]), \
                 mock.patch.object(encoding, "cookie_args", return_value=[]):
                result = encoding.ensure_raw_quality(1, url, "60.00", "75.00", good_180, min_height=360)

            self.assertEqual(result, good_180)
            self.assertTrue(os.path.exists(good_180))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, f"{vid}_360p.mp4")))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, f"{vid}.upgrade.tmp.mp4")))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, f"{vid}.quality.json")))

    def test_ensure_raw_quality_finally_cleans_up_upgrade_part_sidecars(self):
        import os

        vid = "upf12345678"
        url = f"https://www.youtube.com/watch?v={vid}"
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_360 = os.path.join(tmpdir, f"{vid}_360p.mp4")
            with open(raw_360, "wb") as f:
                f.write(b"orig")

            def fail_leaving_part(u, dest, ws, we, extra_args, *, seed_duration_for=None):
                for suffix in ("", ".part", ".ytdl", ".part-Frag2"):
                    with open(f"{dest}{suffix}", "wb") as f:
                        f.write(b"partial")
                return subprocess.CompletedProcess([], 1, "", "interrupted")

            with mock.patch.object(encoding, "RAW_CACHE_DIR", tmpdir), \
                 mock.patch.object(encoding, "_download_section", side_effect=fail_leaving_part), \
                 mock.patch.object(encoding, "probe_height", return_value=360), \
                 mock.patch.object(encoding, "quality_upgrade_clients", return_value=[]), \
                 mock.patch.object(encoding, "cookie_args", return_value=[]):
                out = encoding.ensure_raw_quality(1, url, "60.00", "75.00", raw_360, min_height=1080)

            self.assertEqual(out, raw_360)
            tmp_base = os.path.join(tmpdir, f"{vid}.upgrade.tmp.mp4")
            for suffix in ("", ".part", ".ytdl", ".part-Frag2"):
                self.assertFalse(os.path.exists(f"{tmp_base}{suffix}"), f"leftover: {tmp_base}{suffix}")


class EncodeSongSinglePassTest(unittest.TestCase):
    """
    Guards encode_song's single-pass video-only segment encode (see
    build_song_filter_complex).
    """

    def setUp(self):
        self.style = {
            "canvas": {"width": 1920, "height": 1080, "fps": 30},
            "bar": {"solid_height": 176, "bottom_margin": 67},
            "badge": {"diameter": 206, "margin_right": 72, "center_y_offset": 0},
            "badge_types": {
                "highest_jump": {"line1": "HIGHEST", "line2": "JUMP", "color": [8, 168, 111]},
            },
            "transition": {
                "overlay_duration": 0.7, "overlay_exit_duration": 0.45, "duration": 1.0,
            },
        }
        p1 = mock.patch.object(encoding, "build_overlay_image", return_value=mock.Mock(save=mock.Mock()))
        self.overlay_mock = p1.start(); self.addCleanup(p1.stop)
        p2 = mock.patch.object(encoding, "_cached_duration", return_value=20.0)
        p2.start(); self.addCleanup(p2.stop)
        p3 = mock.patch.object(encoding.os.path, "exists", return_value=True)
        p3.start(); self.addCleanup(p3.stop)
        p4 = mock.patch.object(encoding.os, "remove")
        self.remove_mock = p4.start()
        self.addCleanup(p4.stop)
        p5 = mock.patch.object(
            encoding, "render_bar_animation",
            side_effect=lambda *a, **kw: (kw["out_path"], 813),
        )
        self.bar_anim_mock = p5.start()
        self.addCleanup(p5.stop)

    def _encode(self, **overrides):
        kwargs = dict(
            style=self.style, raw_clip="raw.mp4", rank=1, title="Song", artist="Artist",
            peak=1, entry_type="", views=100, release_date="2026.01.01",
            months_on_chart=1, head_trim=0.0, tail_trim=0.0, clips_dir="clips",
        )
        kwargs.update(overrides)
        return encoding.encode_song(**kwargs)

    def test_encodes_video_only_segment_in_one_pass(self):
        with mock.patch.object(encoding, "_run_ffmpeg") as run_ffmpeg:
            out = self._encode(head_trim=1.0, tail_trim=1.0)

        self.assertEqual(out, "clips/seg_song_rank1.mp4")
        run_ffmpeg.assert_called_once()
        self.assertEqual(self.bar_anim_mock.call_count, 2)
        video_call = run_ffmpeg.call_args
        self.assertIs(video_call.args[0], encoding._build_song_video_cmd)
        video_args = video_call.args[2]
        self.assertEqual(video_args[7], 1.0)   # trim_start
        self.assertEqual(video_args[8], 18.0)  # trim_duration
        self.assertEqual(video_args[9], 540)   # total_frames
        self.assertEqual(video_args[15], "clips/seg_song_rank1.mp4")
        cmd = encoding._build_song_video_cmd(None, *video_args)
        self.assertIn("-an", cmd)
        self.assertNotIn("-ss", cmd)
        self.assertIn("clips/bar_in_song_rank1.mov", cmd)
        self.assertIn("clips/bar_out_song_rank1.mov", cmd)
        fg = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("trim=start_frame=30:end_frame=570,settb=1/30,setpts=PTS-STARTPTS", fg)
        self.assertIn("settb=1/30,setpts=PTS-STARTPTS+0[barin]", fg)
        self.assertIn("settb=1/30,setpts=PTS-STARTPTS+526[barout]", fg)
        self.assertIn("[v0][barin]overlay=x=0:y=813:eof_action=pass:format=auto[v1]", fg)
        self.assertIn("enable='between(n,21,525)'", fg)
        self.assertIn("[v2][barout]overlay=x=0:y=813:eof_action=pass:format=auto[vout]", fg)
        self.assertNotIn("xfade", fg)
        self.assertEqual(
            [c.args[0] for c in self.remove_mock.call_args_list],
            [
                "clips/overlay_song_rank1.png",
                "clips/bar_in_song_rank1.mov",
                "clips/bar_out_song_rank1.mov",
            ],
        )

    def test_edge_clip_shifts_overlay_frames_by_boundary_duration(self):
        with mock.patch.object(encoding, "_run_ffmpeg") as run_ffmpeg:
            self._encode(head_trim=0.0, tail_trim=0.0)

        video_args = run_ffmpeg.call_args.args[2]
        # 20s @ 30fps = 600 frames; 1s bare lead/trail = 30 frames each.
        self.assertEqual(video_args[9], 600)   # total_frames
        self.assertEqual(video_args[11], 30)   # in_start_frame
        self.assertEqual(video_args[12], 51)   # in_end_frame
        self.assertEqual(video_args[13], 556)  # out_start_frame
        self.assertEqual(video_args[14], 570)  # out_end_frame

    def test_unranked_encode_forwards_ranked_false_and_skips_badge(self):
        with mock.patch.object(encoding, "_run_ffmpeg") as run_ffmpeg, \
             mock.patch.object(encoding, "render_badge_animation") as badge_anim, \
             mock.patch.object(encoding, "extract_beat_envelope") as beat_env:
            self._encode(entry_type="highest_jump", ranked=False)

        badge_anim.assert_not_called()
        beat_env.assert_not_called()
        self.assertIs(self.overlay_mock.call_args.kwargs["ranked"], False)
        self.assertEqual(
            [c.kwargs["ranked"] for c in self.bar_anim_mock.call_args_list],
            [False, False],
        )
        # Only 16 base video_args (no badge input arguments appended).
        self.assertEqual(len(run_ffmpeg.call_args.args[2]), 16)

    def test_a_failing_video_encode_still_cleans_up_and_raises(self):
        def _fake_run_ffmpeg(build_cmd, codec, args, error_label):
            if build_cmd is encoding._build_song_video_cmd:
                raise RuntimeError(f"{error_label} failed (ffmpeg exit 1): boom")

        with mock.patch.object(encoding, "_run_ffmpeg", side_effect=_fake_run_ffmpeg):
            with self.assertRaises(RuntimeError):
                self._encode()

        self.assertEqual(
            [c.args[0] for c in self.remove_mock.call_args_list],
            [
                "clips/overlay_song_rank1.png",
                "clips/bar_in_song_rank1.mov",
                "clips/bar_out_song_rank1.mov",
            ],
        )

    def test_badged_song_builds_detached_badge_overlay_and_cleans_all_temps(self):
        with (
            mock.patch.object(encoding, "extract_beat_envelope", return_value=[0.0] * 100) as beat_mock,
            mock.patch.object(encoding, "render_badge_animation") as badge_mock,
            mock.patch.object(encoding, "_run_ffmpeg") as run_ffmpeg,
        ):
            self._encode(entry_type="highest_jump", head_trim=1.0, tail_trim=1.0)

        beat_mock.assert_called_once()
        badge_mock.assert_called_once()
        video_args = run_ffmpeg.call_args.args[2]
        self.assertEqual(video_args[16], "clips/badge_song_rank1.mov")
        cmd = encoding._build_song_video_cmd(None, *video_args)
        self.assertIn("clips/badge_song_rank1.mov", cmd)
        fg = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("[vbar][bdg]overlay=", fg)
        self.assertIn("settb=1/30,setpts=PTS-STARTPTS+10[bdg]", fg)
        self.assertIn(":eof_action=pass:format=auto[vout]", fg)
        self.assertNotIn("enable='between(n,10,", fg)
        self.assertEqual(
            [c.args[0] for c in self.remove_mock.call_args_list],
            [
                "clips/overlay_song_rank1.png",
                "clips/badge_song_rank1.mov",
                "clips/bar_in_song_rank1.mov",
                "clips/bar_out_song_rank1.mov",
            ],
        )

    def test_video_fade_in_and_out_chain_on_vout_and_clamp_on_short_clips(self):
        with mock.patch.object(encoding, "_run_ffmpeg") as run_ffmpeg:
            self._encode(video_fade_in_duration=0.35, video_fade_out_duration=0.50)

        cmd = encoding._build_song_video_cmd(None, *run_ffmpeg.call_args.args[2])
        fg = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("[vout]fade=t=in:st=0:d=0.350,fade=t=out:st=19.466:d=0.500[vfade]", fg)
        self.assertEqual(cmd[cmd.index("-map") + 1], "[vfade]")

        short_style = {
            **self.style,
            "transition": {"overlay_duration": 0.4, "overlay_exit_duration": 0.4, "duration": 0.2},
        }
        with mock.patch.object(encoding, "_cached_duration", return_value=2.0), \
             mock.patch.object(encoding, "_run_ffmpeg") as run_ffmpeg:
            self._encode(style=short_style, video_fade_in_duration=2.0, video_fade_out_duration=2.0)

        cmd_short = encoding._build_song_video_cmd(None, *run_ffmpeg.call_args.args[2])
        fg_short = cmd_short[cmd_short.index("-filter_complex") + 1]
        self.assertIn("fade=t=in:st=0:d=0.885,fade=t=out:st=1.081:d=0.885[vfade]", fg_short)

    def test_act_reaches_the_overlay_image_and_both_bar_animations(self):
        act = {"name": "ITZY", "featured_title": "WANNABE", "debut_year": 2019, "songs": 12}
        with mock.patch.object(encoding, "_run_ffmpeg"):
            self._encode(act=act)
        self.assertEqual(self.overlay_mock.call_args.kwargs["act"], act)
        self.assertEqual([c.kwargs["act"] for c in self.bar_anim_mock.call_args_list], [act, act])

    def test_segment_cache_key_follows_the_act_debut_year_and_songs(self):
        keys = []
        base = {"name": "ITZY", "featured_title": "WANNABE", "debut_year": 2019, "songs": 12}
        with mock.patch.object(encoding.segment_cache, "piece_key", side_effect=lambda k, p, f, s: repr(p)), \
             mock.patch.object(encoding.segment_cache, "fetch", side_effect=lambda key, out: keys.append(key) or True):
            for act in (base, base, {**base, "debut_year": None}, {**base, "songs": 13}, None):
                self._encode(act=act, use_cache=True)
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(len(set(keys)), 4)


class TransitionAndAssemblyCmdTest(unittest.TestCase):
    """Guards video-only transitions and continuous-audio assembly graph construction."""

    VIDEO_FILTER = (
        "[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,fps=30,setsar=1[vout]"
    )

    def test_transition_cmd_is_video_only(self):
        with mock.patch.object(encoding, "_cached_duration", return_value=15.0):
            cmd = encoding._build_transition_cmd(
                None, "raw_a.mp4", "raw_b.mp4", 1920, 1080, 30, "fade", 0.6, "trans.mp4",
            )
        self.assertIn("-an", cmd)
        self.assertNotIn("-c:a", cmd)
        self.assertNotIn("[aout]", cmd)
        fg = cmd[cmd.index("-filter_complex") + 1]
        self.assertNotIn("acrossfade", fg)
        self.assertIn("[vout]", fg)

    def test_concat_filter_graph_builds_sample_exact_audio_with_transitions(self):
        songs = [
            encoding.SongPiece("seg0.mp4", "raw0.mp4", 0.0, 0.6, transition_after="t01.mp4"),
            encoding.SongPiece("seg1.mp4", "raw1.mp4", 0.6, 0.6, transition_after="t12.mp4"),
            encoding.SongPiece("seg2.mp4", "raw2.mp4", 0.6, 0.0, transition_after=None),
        ]
        # 30 fps -> 1600 samples/frame; 18 trans frames -> 28800 samples.
        video_pieces, concat_graph = encoding._build_concat_filter_graph(songs, cw=1920, ch=1080, fps=30)
        self.assertEqual(video_pieces, ["seg0.mp4", "t01.mp4", "seg1.mp4", "t12.mp4", "seg2.mp4"])
        self.assertIn(self.VIDEO_FILTER, concat_graph)
        self.assertIn(f"[1:a]{encoding._CONCAT_AUDIO_FORMAT}[aout]", concat_graph)
        self.assertNotIn("acrossfade", concat_graph)

        plan = encoding._compute_audio_slice_plan(
            songs, seg_frames=[162, 144, 162], trans_frames=[18, 18, 0], fps=30,
        )
        audio_graph = ";\n".join(
            encoding._build_audio_slice_filters(songs, plan, 0, len(songs), 0, 0.0)
        )
        self.assertNotIn("atempo", audio_graph)
        self.assertIn(
            "[0:a]aresample=48000:first_pts=0,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            "apad,atrim=start_sample=0:end_sample=288000,asetpts=PTS-STARTPTS[a0]",
            audio_graph,
        )
        self.assertIn(
            "[1:a]aresample=48000:first_pts=0,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            "apad,atrim=start_sample=0:end_sample=288000,asetpts=PTS-STARTPTS[a1]",
            audio_graph,
        )
        self.assertIn(
            "[2:a]aresample=48000:first_pts=0,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            "apad,atrim=start_sample=0:end_sample=288000,asetpts=PTS-STARTPTS[a2]",
            audio_graph,
        )
        self.assertIn("[a0][a1]acrossfade=ns=28800:o=1[am0]", audio_graph)
        self.assertIn("[am0][a2]acrossfade=ns=28800:o=1[aout]", audio_graph)

    def test_concat_filter_graph_handles_hard_cut_with_short_fade(self):
        songs = [
            encoding.SongPiece("seg0.mp4", "raw0.mp4", 0.0, 0.6, transition_after=None),
            encoding.SongPiece("seg1.mp4", "raw1.mp4", 0.6, 0.0, transition_after=None),
        ]
        video_pieces, concat_graph = encoding._build_concat_filter_graph(songs, cw=1920, ch=1080, fps=30)
        self.assertEqual(video_pieces, ["seg0.mp4", "seg1.mp4"])
        self.assertIn(self.VIDEO_FILTER, concat_graph)
        self.assertIn(f"[1:a]{encoding._CONCAT_AUDIO_FORMAT}[aout]", concat_graph)
        self.assertNotIn("acrossfade", concat_graph)

        plan = encoding._compute_audio_slice_plan(
            songs, seg_frames=[100, 100], trans_frames=[0, 0], fps=30,
        )
        audio_graph = ";\n".join(
            encoding._build_audio_slice_filters(songs, plan, 0, len(songs), 0, 0.0)
        )
        self.assertIn("[0:a]aresample", audio_graph)
        self.assertIn("[1:a]aresample", audio_graph)
        # 5 ms at 48 kHz = 240 samples; song 0 extends by 240, song 1 starts at 0.6s (28800).
        self.assertIn("atrim=start_sample=0:end_sample=160240", audio_graph)
        self.assertIn("atrim=start_sample=28800:end_sample=188800", audio_graph)
        self.assertIn("[a0][a1]acrossfade=ns=240:o=1[aout]", audio_graph)

    def test_concat_filter_graph_supports_single_song(self):
        songs = [encoding.SongPiece("seg0.mp4", "raw0.mp4", 0.0, 0.0, transition_after=None)]
        video_pieces, graph = encoding._build_concat_filter_graph(songs, cw=1920, ch=1080, fps=30)
        self.assertEqual(video_pieces, ["seg0.mp4"])
        self.assertIn(self.VIDEO_FILTER, graph)
        self.assertIn(f"[1:a]{encoding._CONCAT_AUDIO_FORMAT}[aout]", graph)

        plan = encoding._compute_audio_slice_plan(songs, seg_frames=[120], trans_frames=[0], fps=30)
        audio_graph = ";\n".join(encoding._build_audio_slice_filters(songs, plan, 0, 1, 0, 0.0))
        self.assertNotIn("acrossfade", audio_graph)
        self.assertIn("atrim=start_sample=0:end_sample=192000,asetpts=PTS-STARTPTS[aout]", audio_graph)

    def test_concatenate_clips_premixes_audio_for_any_song_count(self):
        for song_count in (1, 2, 3):
            with self.subTest(song_count=song_count), tempfile.TemporaryDirectory() as tmpdir:
                out = f"{tmpdir}/final.mp4"
                songs = [
                    encoding.SongPiece(
                        f"{tmpdir}/seg{i}.mp4", f"{tmpdir}/raw{i}.mp4",
                        0.0 if i == 0 else 0.5,
                        0.0 if i == song_count - 1 else 0.5,
                        transition_after=f"{tmpdir}/trans{i}.mp4" if i < song_count - 1 else None,
                    )
                    for i in range(song_count)
                ]
                recorded = []

                def run_ffmpeg(build_cmd, codec, args, label):
                    cmd = build_cmd(codec, *args)
                    script_path = cmd[cmd.index("-filter_complex_script") + 1]
                    recorded.append((cmd, Path(script_path).read_text(encoding="utf-8")))
                    if cmd[-1].endswith(".wav"):
                        Path(cmd[-1]).touch()

                with mock.patch.object(encoding, "_probe_frame_count", return_value=30), \
                     mock.patch.object(encoding, "_run_ffmpeg", side_effect=run_ffmpeg):
                    encoding.concatenate_clips(
                        songs, output_path=out, cw=320, ch=180, fps=30, fade_in_duration=0.4,
                    )

                self.assertEqual(len(recorded), 2)
                wav_cmd, wav_script = recorded[0]
                concat_cmd, concat_script = recorded[1]
                self.assertTrue(wav_cmd[-1].endswith(".wav"))
                self.assertEqual(wav_cmd.count("-i"), song_count)
                self.assertIn("pcm_f32le", wav_cmd)
                self.assertIn("-rf64", wav_cmd)
                self.assertEqual("acrossfade" in wav_script, song_count > 1)
                self.assertIn("afade=t=in:st=0:d=0.400:curve=qsin", wav_script)
                self.assertEqual(concat_cmd.count("-i"), 2)
                self.assertEqual(concat_cmd[1:6], ["-f", "concat", "-safe", "0", "-i"])
                self.assertEqual(concat_cmd[7:9], ["-i", wav_cmd[-1]])
                self.assertIn(f"[1:a]{encoding._CONCAT_AUDIO_FORMAT}[aout]", concat_script)
                self.assertNotIn("acrossfade", concat_script)
                self.assertEqual(list(Path(tmpdir).iterdir()), [])

    def test_concatenate_clips_applies_audio_fade_out_for_single_and_multi_song(self):
        for song_count in (1, 3):
            with self.subTest(song_count=song_count), tempfile.TemporaryDirectory() as tmpdir:
                out = f"{tmpdir}/final.mp4"
                songs = [
                    encoding.SongPiece(
                        f"{tmpdir}/seg{i}.mp4", f"{tmpdir}/raw{i}.mp4",
                        0.0 if i == 0 else 0.5,
                        0.0 if i == song_count - 1 else 0.5,
                        transition_after=f"{tmpdir}/trans{i}.mp4" if i < song_count - 1 else None,
                    )
                    for i in range(song_count)
                ]
                recorded = []

                def run_ffmpeg(build_cmd, codec, args, label):
                    cmd = build_cmd(codec, *args)
                    script_path = cmd[cmd.index("-filter_complex_script") + 1]
                    recorded.append(Path(script_path).read_text(encoding="utf-8"))
                    if cmd[-1].endswith(".wav"):
                        Path(cmd[-1]).touch()

                with mock.patch.object(encoding, "_probe_frame_count", return_value=90), \
                     mock.patch.object(encoding, "_run_ffmpeg", side_effect=run_ffmpeg):
                    encoding.concatenate_clips(
                        songs, output_path=out, cw=320, ch=180, fps=30,
                        fade_in_duration=0.5, fade_out_duration=0.75,
                    )

                audio_script = recorded[0]
                self.assertEqual(audio_script.count("afade=t=in:"), 1)
                self.assertEqual(audio_script.count("afade=t=out:"), 1)
                self.assertIn("afade=t=in:st=0:d=0.500:curve=qsin", audio_script)
                self.assertIn("afade=t=out:st=", audio_script)
                self.assertIn(":d=0.750:curve=qsin", audio_script)

    def test_concatenate_clips_cleans_up_filter_script_on_failure(self):
        songs = [encoding.SongPiece("seg0.mp4", "raw0.mp4", 0.0, 0.0)]
        with tempfile.TemporaryDirectory() as tmpdir:
            out = f"{tmpdir}/final.mp4"
            script = f"{out}.filter.txt"
            with mock.patch.object(encoding, "_probe_frame_count", return_value=90), \
                 mock.patch.object(encoding, "_run_ffmpeg", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    encoding.concatenate_clips(songs, output_path=out, cw=320, ch=180, fps=30)
            self.assertFalse(encoding.os.path.exists(script))
            self.assertFalse(Path(f"{out}.vconcat.txt").exists())

    def test_concatenate_clips_bounds_cli_length_and_cleans_up_for_205_songs(self):
        for fail_batch in (False, True):
            with self.subTest(fail_batch=fail_batch), tempfile.TemporaryDirectory() as tmpdir:
                out = f"{tmpdir}/final.mp4"
                prefix = "path with spaces " + "x" * 100
                songs = [
                    encoding.SongPiece(f"{prefix}/seg{i}.mp4", f"{prefix}/raw{i}.mp4", 0.0, 0.0,
                                       transition_after=f"{prefix}/trans{i}.mp4")
                    for i in range(205)
                ]
                commands = []
                batch_input_counts = []

                def run_ffmpeg(build_cmd, codec, args, label):
                    cmd = build_cmd(codec, *args)
                    commands.append(cmd)
                    self.assertLess(len(subprocess.list2cmdline(cmd)), 8000)
                    self.assertLessEqual(cmd.count("-i"), 32)
                    if cmd[-1].endswith(".wav"):
                        batch_input_counts.append(cmd.count("-i"))
                        self.assertIsNone(codec)
                        self.assertIn("pcm_f32le", cmd)
                        self.assertIn("-rf64", cmd)
                        Path(cmd[-1]).touch()
                        if fail_batch and len(commands) == 2:
                            raise RuntimeError("batch failed")
                    else:
                        self.assertEqual(cmd.count("-i"), 2)
                        self.assertEqual(cmd[1:6], ["-f", "concat", "-safe", "0", "-i"])
                        lines = Path(cmd[6]).read_text(encoding="utf-8").splitlines()
                        self.assertEqual(lines[0], "ffconcat version 1.0")
                        self.assertEqual(sum(line.startswith("file ") for line in lines), 409)

                with mock.patch.object(encoding, "_probe_frame_count", return_value=30), \
                     mock.patch.object(encoding, "_run_ffmpeg", side_effect=run_ffmpeg):
                    if fail_batch:
                        with self.assertRaisesRegex(RuntimeError, "batch failed"):
                            encoding.concatenate_clips(songs, output_path=out, codec="h264_nvenc")
                    else:
                        encoding.concatenate_clips(songs, output_path=out, codec="h264_nvenc")
                self.assertEqual(len(commands), 2 if fail_batch else 9)
                if not fail_batch:
                    self.assertEqual(batch_input_counts, [32, 32, 32, 32, 32, 32, 13, 7])
                self.assertEqual(list(Path(tmpdir).iterdir()), [])

    @unittest.skipUnless(_HAS_FFMPEG, "ffmpeg and ffprobe are required")
    def test_multilevel_batched_concat_matches_single_batch_with_utf8_apostrophe_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            songs = []
            transition = f"{tmpdir}/transition.mp4"
            for i in range(5):
                rate, sr = ("24000/1001", 44100) if i % 2 else ("30", 48000)
                raw = f"{tmpdir}/raw{i}.mp4"
                seg = f"{tmpdir}/seg_강남_it's rank{i}.mp4"
                subprocess.run([
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=96x64:r={rate}:d=2",
                    "-f", "lavfi", "-i", f"anoisesrc=seed={i}:r={sr}:d=2",
                    "-c:v", "libx264", "-c:a", "aac", raw,
                ], check=True)
                subprocess.run([
                    "ffmpeg", "-v", "error", "-i", raw, "-vf", "fps=30",
                    "-an", "-frames:v", "31", "-c:v", "libx264", seg,
                ], check=True)
                songs.append(encoding.SongPiece(
                    seg, raw, 0.0 if i == 0 else 0.1, 0.1,
                    transition_after=None if i == 1 else transition,
                ))
            subprocess.run([
                "ffmpeg", "-v", "error", "-i", songs[0].video_path,
                "-frames:v", "3", "-c:v", "libx264", transition,
            ], check=True)

            sample_counts = []
            for batch_size in (2, 32):
                final = f"{tmpdir}/final_{batch_size}.mp4"
                encoding.concatenate_clips(songs, output_path=final, cw=96, ch=64, fps=30,
                                           fade_in_duration=0.4, _audio_batch_size=batch_size)
                self.assertEqual(_count_video_frames(final), 164)
                sr, samples = _decode_mono_pcm(final, f"{tmpdir}/decoded_{batch_size}.wav")
                self.assertEqual(_find_level_dips(samples[sr // 2:], sr), [])
                self.assertLessEqual(abs(len(samples) - 164 * (sr // 30)), 1024)
                sample_counts.append(len(samples))
            self.assertEqual(sample_counts[0], sample_counts[1])
            self.assertEqual(list(Path(tmpdir).glob("final_*.mp4.*")), [])

    def test_encode_song_and_transition_cap_20s_raw_clip_to_max_duration(self):
        style = {
            "canvas": {"width": 1920, "height": 1080, "fps": 30},
            "bar": {"solid_height": 176, "bottom_margin": 67},
            "badge": {"diameter": 206, "margin_right": 72, "center_y_offset": 0},
            "badge_types": {},
            "transition": {"overlay_duration": 0.7, "overlay_exit_duration": 0.45, "duration": 1.0},
        }
        with mock.patch.object(encoding, "build_overlay_image", return_value=mock.Mock(save=mock.Mock())), \
             mock.patch.object(encoding, "_cached_duration", return_value=20.02), \
             mock.patch.object(encoding.os.path, "exists", return_value=True), \
             mock.patch.object(encoding.os, "remove"), \
             mock.patch.object(encoding, "render_bar_animation", side_effect=lambda *a, **kw: (kw["out_path"], 813)), \
             mock.patch.object(encoding, "_run_ffmpeg") as run_ffmpeg:
            encoding.encode_song(
                style, "raw_20s.mp4", rank=1, title="Song", artist="Artist",
                peak=1, entry_type="", views=100, release_date="2026.01.01",
                months_on_chart=1, head_trim=1.0, tail_trim=1.0, clips_dir="clips",
                max_duration=15.0,
            )
        video_args = run_ffmpeg.call_args.args[2]
        self.assertEqual(video_args[7], 1.0)
        self.assertEqual(video_args[8], 13.0)
        self.assertEqual(video_args[9], 390)

        with mock.patch.object(encoding, "_cached_duration", return_value=20.02):
            cmd = encoding._build_transition_cmd(
                None, "raw_a.mp4", "raw_b.mp4", 1920, 1080, 30, "fade", 1.0, "trans.mp4",
                max_duration=15.0,
            )
        fg = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("trim=start_frame=420:end_frame=450", fg)

    def test_av1_inputs_use_libaom_decoder_and_bypass_cuda_decode(self):
        with mock.patch.object(encoding, "_cached_video_codec", return_value="av1"), \
             mock.patch.object(encoding, "_has_libaom_av1_decoder", return_value=True), \
             mock.patch.object(encoding, "_fits_canvas", return_value=True), \
             mock.patch.object(encoding, "_cached_duration", return_value=15.0):
            song_cmd = encoding._build_song_video_cmd(
                "cuda", "av1_clip.mp4", "hold.png", "in.mov", "out.mov",
                1920, 1080, 30, 0.4, 4.8, 144, 813, 0, 15, 129, 144, "seg.mp4",
            )
            trans_cmd = encoding._build_transition_cmd(
                None, "av1_a.mp4", "av1_b.mp4", 1920, 1080, 30, "fade", 0.4, "t.mp4",
            )
        self.assertNotIn("-hwaccel", song_cmd)
        self.assertEqual(song_cmd[1:4], ["-c:v", "libaom-av1", "-i"])
        self.assertEqual(trans_cmd[1:9], ["-c:v", "libaom-av1", "-i", "av1_a.mp4", "-c:v", "libaom-av1", "-i", "av1_b.mp4"])

    def test_real_ffmpeg_20s_clips_capped_to_15s_stay_frame_and_sample_aligned(self):
        import copy
        import os
        import shutil
        from render.overlay import load_style
        from tests.test_audio_seams import _count_video_frames, _decode_mono_pcm, _find_level_dips

        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            self.skipTest("ffmpeg and ffprobe are required")

        cw, ch, fps = 320, 180, 30
        style = copy.deepcopy(load_style())
        style["canvas"] = {"width": cw, "height": ch, "fps": fps}
        trans_dur = style["transition"]["duration"]

        with tempfile.TemporaryDirectory() as work:
            raws = []
            for idx, seed in enumerate((101, 202)):
                raw_path = os.path.join(work, f"raw20_{idx}.mp4")
                subprocess.run([
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", f"testsrc2=size={cw}x{ch}:rate=30:duration=20",
                    "-f", "lavfi", "-i", f"anoisesrc=color=white:amplitude=0.3:seed={seed}:sample_rate=44100:duration=20",
                    "-af", "aformat=channel_layouts=stereo",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", raw_path,
                ], check=True)
                self.addCleanup(encoding._forget_duration, raw_path)
                raws.append(raw_path)

            seg0 = encoding.encode_song(
                style, raws[0], rank=2, title="s0", artist="a",
                peak=1, entry_type="", views=1, release_date="2026.01.01",
                months_on_chart=1, codec=None, head_trim=0.0, tail_trim=trans_dur,
                clips_dir=work, max_duration=15.0,
            )
            seg1 = encoding.encode_song(
                style, raws[1], rank=1, title="s1", artist="b",
                peak=1, entry_type="", views=1, release_date="2026.01.01",
                months_on_chart=1, codec=None, head_trim=trans_dur, tail_trim=0.0,
                clips_dir=work, max_duration=15.0,
            )
            trans = os.path.join(work, "t01.mp4")
            encoding.encode_transition(
                raws[0], raws[1], cw, ch, fps, trans,
                codec=None, video_transition="fade", duration=trans_dur, max_duration=15.0,
            )
            final = os.path.join(work, "final_15s.mp4")
            encoding.concatenate_clips(
                [
                    encoding.SongPiece(seg0, raws[0], 0.0, trans_dur, transition_after=trans),
                    encoding.SongPiece(seg1, raws[1], trans_dur, 0.0, transition_after=None),
                ],
                output_path=final, codec=None, cw=cw, ch=ch, fps=fps,
            )

            expected_frames = round((30.0 - trans_dur) * fps)
            frames = _count_video_frames(final)
            self.assertEqual(frames, expected_frames)
            sr, samples = _decode_mono_pcm(final, os.path.join(work, "final.wav"))
            expected_samples = frames * (sr // fps)
            self.assertGreaterEqual(len(samples), expected_samples)
            self.assertLessEqual(len(samples), expected_samples + 2048)
            self.assertEqual(_find_level_dips(samples, sr), [])


class SafeFilenameTest(unittest.TestCase):
    def test_slugifies_and_truncates(self):
        self.assertEqual(encoding.safe_filename("Hello, World!"), "hello_world")
        self.assertLessEqual(len(encoding.safe_filename("x" * 200)), 50)

    def test_non_ascii_titles_still_produce_a_usable_slug(self):
        self.assertNotIn("/", encoding.safe_filename("설탕 허니 아이스티"))


if __name__ == "__main__":
    unittest.main()
