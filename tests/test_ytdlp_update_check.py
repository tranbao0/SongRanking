import contextlib
from contextlib import ExitStack
import io
import json
import subprocess
import tempfile
import unittest
import urllib.error
import urllib.request
from importlib import metadata
from pathlib import Path
from unittest import mock

import run


class UpdateCheckTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.cache = Path(directory) / "check.json"
        stack.enter_context(mock.patch.object(run, "_YT_DLP_CHECK_CACHE", self.cache))
        self.process = stack.enter_context(mock.patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", ""),
        ))

    def test_checks_pypi_once_and_prints_upgrade_command(self):
        response = json.dumps({"info": {"version": "2026.11.2"}}).encode()
        output = io.StringIO()
        with mock.patch.object(urllib.request, "urlopen", return_value=io.BytesIO(response)) as fetch, \
             mock.patch.object(metadata, "version", return_value="2026.10.26"), \
             contextlib.redirect_stdout(output):
            run.ensure_yt_dlp_up_to_date()
            run.ensure_yt_dlp_up_to_date()
        self.process.assert_not_called()
        fetch.assert_called_once_with("https://pypi.org/pypi/yt-dlp/json", timeout=5)
        self.assertEqual(json.loads(self.cache.read_text())["latest_version"], "2026.11.2")
        self.assertEqual(output.getvalue(), '[yt-dlp] Update available: 2026.10.26 -> 2026.11.2 '
                         '(run: pip install -U "yt-dlp[default,deno]")\n')

    def test_failed_check_leaves_no_cache(self):
        with mock.patch.object(urllib.request, "urlopen", side_effect=urllib.error.URLError("offline")):
            run.ensure_yt_dlp_up_to_date()
        self.assertFalse(self.cache.exists())
        self.process.assert_not_called()
