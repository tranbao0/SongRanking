import inspect
import os
import subprocess
import unittest
from unittest import mock

from . import context
import run
from render import pipeline
from shared import config, metadata, ytdlp_throttle


class CommandTest(unittest.TestCase):
    def test_uses_packaged_javascript_runtimes(self):
        args = ytdlp_throttle.ytdlp_cmd("video")
        self.assertEqual(args[3:-1], ["--js-runtimes", "deno", "--js-runtimes", "node"])


class GuestPacingDefaultsTest(unittest.TestCase):
    def test_min_request_interval_defaults_for_guest_and_stays_overridable(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("YTDLP_MIN_REQUEST_INTERVAL", None)
            self.assertEqual(config.ytdlp_min_request_interval(), 8.0)
        with mock.patch.dict(os.environ, {"YTDLP_MIN_REQUEST_INTERVAL": "3.5"}):
            self.assertEqual(config.ytdlp_min_request_interval(), 3.5)

    def test_pipeline_download_workers_defaults_to_guest_pacing(self):
        default_workers = inspect.signature(pipeline.run_pipeline).parameters["download_workers"].default
        self.assertEqual(default_workers, config.DEFAULT_DOWNLOAD_WORKERS)
        self.assertEqual(config.DEFAULT_DOWNLOAD_WORKERS, 2)

    def test_cli_download_workers_uses_config_default_and_honors_override(self):
        with mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             mock.patch.object(run, "ensure_yt_dlp_up_to_date"), \
             mock.patch.object(run, "run_pipeline") as run_pipeline:
            with mock.patch("sys.argv", ["run.py", "chart", "--name", "kpop_alltime"]):
                run.main()
            self.assertEqual(run_pipeline.call_args.kwargs["download_workers"], config.DEFAULT_DOWNLOAD_WORKERS)

            run_pipeline.reset_mock()
            with mock.patch("sys.argv", ["run.py", "chart", "--name", "kpop_alltime", "--download-workers", "5"]):
                run.main()
            self.assertEqual(run_pipeline.call_args.kwargs["download_workers"], 5)

    def test_fallback_clients_use_web_embedded(self):
        self.assertEqual(ytdlp_throttle.DOWNLOAD_FALLBACK_CLIENTS, ["web_embedded"])
        self.assertEqual(ytdlp_throttle.download_fallback_clients(), ["web_embedded"])
        self.assertEqual(ytdlp_throttle.quality_upgrade_clients(), ["web_embedded"])

    def test_backoff_scales_above_guest_interval(self):
        with mock.patch.object(ytdlp_throttle, "_backoff_interval", 0), \
             mock.patch.object(ytdlp_throttle.config, "ytdlp_min_request_interval", return_value=8.0):
            ytdlp_throttle.note_rate_limit()
            self.assertEqual(ytdlp_throttle._backoff_interval, 16.0)
            ytdlp_throttle.note_rate_limit()
            self.assertEqual(ytdlp_throttle._backoff_interval, 32.0)
            for _ in range(5):
                ytdlp_throttle.note_rate_limit()
            self.assertEqual(ytdlp_throttle._backoff_interval, 64.0)
            for _ in range(15):
                ytdlp_throttle.note_success()
            self.assertEqual(ytdlp_throttle._backoff_interval, 0.0)


class FallbackTest(unittest.TestCase):
    def test_timeout_uses_next_client_with_pot_and_the_same_timeout(self):
        timeout = subprocess.TimeoutExpired([], 12)
        success = subprocess.CompletedProcess([], 0, "metadata", "")
        with mock.patch.object(ytdlp_throttle, "throttle"), \
             mock.patch.object(ytdlp_throttle, "pot_extractor_args", return_value=["--extractor-args", "pot:base_url=local"]), \
             mock.patch.object(ytdlp_throttle.config, "ytdlp_download_attempt_timeout", return_value=12), \
             mock.patch.object(ytdlp_throttle, "download_fallback_clients", return_value=["mweb"]), \
             mock.patch.object(subprocess, "run", side_effect=[timeout, success]) as process:
            self.assertIs(ytdlp_throttle.run_ytdlp("video"), success)
        self.assertEqual(process.call_count, 2)
        for call in process.call_args_list:
            self.assertIn("pot:base_url=local", call.args[0])
            self.assertEqual(call.kwargs["timeout"], 12)
        self.assertIn("youtube:player_client=mweb", process.call_args.args[0])

    def test_backoff_increases_and_decays_toward_the_configured_interval(self):
        with mock.patch.object(ytdlp_throttle, "_backoff_interval", 0), \
             mock.patch.object(ytdlp_throttle.config, "ytdlp_min_request_interval", return_value=1):
            ytdlp_throttle.note_rate_limit()
            self.assertEqual(ytdlp_throttle._backoff_interval, 2)
            for _ in range(10):
                ytdlp_throttle.note_rate_limit()
            self.assertEqual(ytdlp_throttle._backoff_interval, 16)
            for _ in range(10):
                ytdlp_throttle.note_success()
            self.assertEqual(ytdlp_throttle._backoff_interval, 0)

    def test_not_aired_premiere_stays_terminal_for_downloads_but_unresolved_for_metadata(self):
        kind = ytdlp_throttle.YtdlpErrorKind
        messages = {
            "https://www.youtube.com/watch?v=Premiere001": "Premieres in 3 hours",
            "https://www.youtube.com/watch?v=LiveEvent01": "This live event will begin in 2 days.",
            "https://www.youtube.com/watch?v=Private0001": "Private video. Sign in if you've been granted access",
        }
        for message in messages.values():
            self.assertIs(ytdlp_throttle.classify_ytdlp_error(message), kind.TERMINAL)

        def _fail(url):
            raise subprocess.CalledProcessError(1, ["yt-dlp"], stderr=f"ERROR: [youtube] x: {messages[url]}")

        with mock.patch.object(metadata, "fetch_metadata", side_effect=_fail), \
             mock.patch("builtins.print"):
            self.assertEqual(metadata.batch_fetch_metadata(list(messages)), {})
        self.assertEqual(
            sorted(metadata.get_last_lookup_errors()),
            ["Premieres in 3 hours", "This live event will begin in 2 days."],
        )

    def test_recoverable_client_messages_can_include_video_unavailable(self):
        classify = ytdlp_throttle.classify_ytdlp_error
        kind = ytdlp_throttle.YtdlpErrorKind
        self.assertIs(classify("Video unavailable. Sign in to confirm you're not a bot."), kind.BOT_OR_CLIENT)
        self.assertIs(classify("Video unavailable. Sign in to confirm your age."), kind.BOT_OR_CLIENT)
        self.assertIs(classify("Video unavailable. Only images are available."), kind.BOT_OR_CLIENT)
        self.assertIs(classify("Video unavailable"), kind.TERMINAL)
        self.assertIs(classify("HTTP Error 429", shutdown_requested=True), kind.INTERRUPTED)
