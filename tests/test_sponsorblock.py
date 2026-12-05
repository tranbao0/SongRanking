import unittest
from unittest import mock

import requests

from . import context  # noqa: F401
from render import sponsorblock


class SponsorBlockExtractVideoIdTest(unittest.TestCase):
    def test_extracts_id_from_watch_urls(self):
        self.assertEqual(
            sponsorblock.extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            sponsorblock.extract_video_id(
                "https://www.youtube.com/watch?feature=share&v=aB_12-34cDe&t=30"
            ),
            "aB_12-34cDe",
        )
        self.assertEqual(
            sponsorblock.extract_video_id("https://m.youtube.com/watch?v=xY9_0-ZaBcD&list=PL123"),
            "xY9_0-ZaBcD",
        )

    def test_extracts_id_from_short_embed_and_youtu_be_urls(self):
        self.assertEqual(
            sponsorblock.extract_video_id("https://youtu.be/dQw4w9WgXcQ"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            sponsorblock.extract_video_id("https://youtu.be/dQw4w9WgXcQ?si=token&t=15"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            sponsorblock.extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            sponsorblock.extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            sponsorblock.extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            sponsorblock.extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ?autoplay=1"),
            "dQw4w9WgXcQ",
        )

    def test_rejects_invalid_urls_and_overlong_ids(self):
        bad_inputs = [
            "",
            None,
            "not-a-url",
            "dQw4w9WgXcQ",
            "https://example.com/page",
            "https://www.youtube.com/watch?list=PL12345678901",
            "https://www.youtube.com/watch?v=short",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ1",
            "https://www.youtube.com/watch?feature=share&v=dQw4w9WgXcQ123&t=10",
            "https://youtu.be/dQw4w9WgXcQ12",
            "https://www.youtube.com/shorts/dQw4w9WgXcQ99",
            "https://www.youtube.com/embed/dQw4w9WgXcQ_extra",
            "http://[invalid",
        ]
        for value in bad_inputs:
            with self.subTest(value=value):
                self.assertIsNone(sponsorblock.extract_video_id(value))

    def test_rejects_non_youtube_hosts_and_non_http_schemes(self):
        disallowed = [
            "https://example.com/watch?v=dQw4w9WgXcQ",
            "https://example.com/shorts/dQw4w9WgXcQ",
            "https://example.com/embed/dQw4w9WgXcQ",
            "https://evil-youtube.com/watch?v=dQw4w9WgXcQ",
            "ftp://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "javascript://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "youtube.com/watch?v=dQw4w9WgXcQ",
            "youtu.be/dQw4w9WgXcQ",
        ]
        for value in disallowed:
            with self.subTest(value=value):
                self.assertIsNone(sponsorblock.extract_video_id(value))
                with (
                    mock.patch.object(sponsorblock, "ENABLED", True),
                    mock.patch.object(sponsorblock.requests, "get") as get_mock,
                ):
                    self.assertEqual(sponsorblock.fetch_offtopic_segments(value), [])
                    get_mock.assert_not_called()

    def test_accepts_http_and_supported_youtube_hosts(self):
        allowed = [
            "http://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "http://youtu.be/dQw4w9WgXcQ",
            "https://music.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtube-nocookie.com/embed/dQw4w9WgXcQ",
            "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ",
        ]
        for value in allowed:
            with self.subTest(value=value):
                self.assertEqual(sponsorblock.extract_video_id(value), "dQw4w9WgXcQ")


class SponsorBlockFetchOfftopicTest(unittest.TestCase):
    def test_parses_clamps_sorts_and_merges_segments(self):
        response = mock.Mock(status_code=200)
        response.json.return_value = [
            {"segment": [140.0, 210.0]},
            {"segment": [-5.0, 22.0]},
            {"segment": [22.0, 35.0]},
            {"segment": [30.0, 40.0]},
            {"segment": [10.0, 15.0]},
            {"segment": [90.0, 90.0]},
            {"segment": [100.0, 95.0]},
            {"segment": [190.0, 200.0]},
        ]
        with (
            mock.patch.object(sponsorblock, "ENABLED", True),
            mock.patch.object(sponsorblock.requests, "get", return_value=response) as get_mock,
        ):
            segments = sponsorblock.fetch_offtopic_segments(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                duration=180.0,
            )

        self.assertEqual(segments, [(0.0, 40.0), (140.0, 180.0)])
        get_mock.assert_called_once_with(
            sponsorblock.API_URL,
            params={"videoID": "dQw4w9WgXcQ", "category": "music_offtopic"},
            timeout=sponsorblock.DEFAULT_TIMEOUT,
        )

    def test_non_200_responses_return_empty(self):
        for status in (404, 429, 500, 503):
            with self.subTest(status=status):
                response = mock.Mock(status_code=status)
                with (
                    mock.patch.object(sponsorblock, "ENABLED", True),
                    mock.patch.object(sponsorblock.requests, "get", return_value=response),
                ):
                    self.assertEqual(
                        sponsorblock.fetch_offtopic_segments(
                            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                            duration=200.0,
                        ),
                        [],
                    )

    def test_request_exceptions_fail_open(self):
        for exc in (requests.Timeout("timed out"), requests.ConnectionError("offline")):
            with self.subTest(exc=type(exc).__name__):
                with (
                    mock.patch.object(sponsorblock, "ENABLED", True),
                    mock.patch.object(sponsorblock.requests, "get", side_effect=exc),
                ):
                    self.assertEqual(
                        sponsorblock.fetch_offtopic_segments(
                            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                            duration=200.0,
                        ),
                        [],
                    )

    def test_malformed_and_non_list_json_and_bad_entries_fail_open(self):
        bad_json_resp = mock.Mock(status_code=200)
        bad_json_resp.json.side_effect = ValueError("not json")
        with (
            mock.patch.object(sponsorblock, "ENABLED", True),
            mock.patch.object(sponsorblock.requests, "get", return_value=bad_json_resp),
        ):
            self.assertEqual(
                sponsorblock.fetch_offtopic_segments("https://youtu.be/dQw4w9WgXcQ"),
                [],
            )

        non_list_resp = mock.Mock(status_code=200)
        non_list_resp.json.return_value = {"segment": [0.0, 10.0]}
        with (
            mock.patch.object(sponsorblock, "ENABLED", True),
            mock.patch.object(sponsorblock.requests, "get", return_value=non_list_resp),
        ):
            self.assertEqual(
                sponsorblock.fetch_offtopic_segments("https://youtu.be/dQw4w9WgXcQ"),
                [],
            )

        mixed_resp = mock.Mock(status_code=200)
        mixed_resp.json.return_value = [
            "bad-entry",
            {},
            {"segment": "not-a-pair"},
            {"segment": [10.0]},
            {"segment": [float("nan"), 10.0]},
            {"segment": [0.0, float("inf")]},
            {"segment": [True, 10.0]},
            {"segment": ["bad", 20.0]},
            {"segment": [50.0, 65.5]},
        ]
        with (
            mock.patch.object(sponsorblock, "ENABLED", True),
            mock.patch.object(sponsorblock.requests, "get", return_value=mixed_resp),
        ):
            self.assertEqual(
                sponsorblock.fetch_offtopic_segments("https://youtu.be/dQw4w9WgXcQ"),
                [(50.0, 65.5)],
            )

    def test_disabled_shutdown_and_invalid_url_skip_http_call(self):
        with (
            mock.patch.object(sponsorblock, "ENABLED", False),
            mock.patch.object(sponsorblock.requests, "get") as get_mock,
        ):
            self.assertEqual(
                sponsorblock.fetch_offtopic_segments("https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
                [],
            )
            get_mock.assert_not_called()

        with (
            mock.patch.object(sponsorblock, "ENABLED", True),
            mock.patch.object(sponsorblock.shutdown, "requested", return_value=True),
            mock.patch.object(sponsorblock.requests, "get") as get_mock,
        ):
            self.assertEqual(
                sponsorblock.fetch_offtopic_segments("https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
                [],
            )
            get_mock.assert_not_called()

        with (
            mock.patch.object(sponsorblock, "ENABLED", True),
            mock.patch.object(sponsorblock.requests, "get") as get_mock,
        ):
            self.assertEqual(
                sponsorblock.fetch_offtopic_segments("https://example.com/not-youtube"),
                [],
            )
            get_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
