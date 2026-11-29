import unittest
from contextlib import ExitStack
from unittest import mock

from . import context
from render import heatmap


class HeatmapTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.ydl = stack.enter_context(mock.patch.object(heatmap.yt_dlp, "YoutubeDL"))
        stack.enter_context(mock.patch("shared.ytdlp_throttle.throttle"))
        stack.enter_context(mock.patch("shared.ytdlp_throttle.note_success"))
        stack.enter_context(mock.patch("shared.ytdlp_throttle.note_rate_limit"))
        self.config = stack.enter_context(mock.patch.object(heatmap, "config"))
        self.config.ytdlp_download_attempt_timeout.return_value = 45
        self.config.ytdlp_pot_base_url.return_value = "http://localhost:4417"
        self.config.ytdlp_cookies_file.return_value = r"C:\Downloads\cookies.txt"
        self.extract = self.ydl.return_value.__enter__.return_value.extract_info

    def test_missing_heatmap_needs_one_watch_page_attempt(self):
        self.extract.return_value = {"duration": 200}
        self.assertEqual(heatmap._fetch_heatmap("video"), (None, 200))
        self.ydl.assert_called_once()
        opts = self.ydl.call_args.args[0]
        self.assertEqual(opts["socket_timeout"], 30)
        self.assertTrue(opts["ignore_no_formats_error"])
        self.assertEqual(opts["js_runtimes"], {"deno": {"path": None}, "node": {"path": None}})
        self.assertEqual(opts["extractor_args"]["youtube"]["player_client"], ["web"])
        self.assertIn("js", opts["extractor_args"]["youtube"]["player_skip"])
        self.assertEqual(opts["extractor_args"]["youtube"]["skip"], ["dash", "hls"])
        self.assertEqual(opts["extractor_args"]["youtubepot-bgutilhttp"], {
            "base_url": ["http://localhost:4417"],
        })
        self.assertNotIn("remote_components", opts)

    def test_bot_warning_retries_with_cookies(self):
        replay = [{"start_time": 20, "end_time": 23, "value": 0.9}]

        def extract(url, download):
            opts = self.ydl.call_args.args[0]
            if "cookiefile" not in opts:
                opts["logger"].warning("Video unavailable. Sign in to confirm you're not a bot.")
                return {}
            return {"heatmap": replay, "duration": 200}

        self.extract.side_effect = extract
        self.assertEqual(heatmap._fetch_heatmap("video"), (replay, 200))
        self.assertEqual(self.ydl.call_count, 2)
        self.assertEqual(self.ydl.call_args.args[0]["cookiefile"], r"C:\Downloads\cookies.txt")

    def test_rate_limit_backs_off_without_retrying(self):
        self.extract.side_effect = heatmap.yt_dlp.utils.DownloadError("HTTP Error 429")
        self.assertEqual(heatmap._fetch_heatmap("video"), (None, None))
        self.ydl.assert_called_once()
        heatmap.ytdlp_throttle.note_rate_limit.assert_called_once()
