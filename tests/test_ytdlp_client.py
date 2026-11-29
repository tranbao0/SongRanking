import subprocess
import unittest
from unittest import mock

from . import context
from shared import ytdlp_throttle


class CommandTest(unittest.TestCase):
    def test_uses_packaged_javascript_runtimes(self):
        args = ytdlp_throttle.ytdlp_cmd("video")
        self.assertEqual(args[3:-1], ["--js-runtimes", "deno", "--js-runtimes", "node"])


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

    def test_recoverable_client_messages_can_include_video_unavailable(self):
        classify = ytdlp_throttle.classify_ytdlp_error
        kind = ytdlp_throttle.YtdlpErrorKind
        self.assertIs(classify("Video unavailable. Sign in to confirm you're not a bot."), kind.BOT_OR_CLIENT)
        self.assertIs(classify("Video unavailable. Sign in to confirm your age."), kind.BOT_OR_CLIENT)
        self.assertIs(classify("Video unavailable. Only images are available."), kind.BOT_OR_CLIENT)
        self.assertIs(classify("Video unavailable"), kind.TERMINAL)
        self.assertIs(classify("HTTP Error 429", shutdown_requested=True), kind.INTERRUPTED)
