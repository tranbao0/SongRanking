import os
import socket
import subprocess
import sys
import tempfile
import unittest

from . import context


class ConfigurationTest(unittest.TestCase):
    def run_from_another_directory(self, source):
        with tempfile.TemporaryDirectory() as directory:
            env = os.environ.copy()
            env.pop("YOUTUBE_API_KEY", None)
            env.pop("GEMINI_API_KEY", None)
            return subprocess.run(
                [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(context._SRC)!r})\n" + source],
                cwd=directory, env=env, capture_output=True, text=True,
            )

    def test_default_paths_work_from_another_directory(self):
        result = self.run_from_another_directory(
            "from pathlib import Path\n"
            "from render import chart_state, encoding, overlay\n"
            "assert overlay.load_style()['canvas']['width'] > 0\n"
            "assert Path(chart_state.DATA_FILE).is_absolute()\n"
            "assert Path(encoding.RAW_CACHE_DIR).is_absolute()\n"
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_import_does_not_configure_runtime(self):
        result = self.run_from_another_directory(
            "import dotenv, sys\n"
            "from unittest.mock import patch\n"
            "with patch.object(dotenv, 'load_dotenv') as load, "
            "patch.object(sys.stdout, 'reconfigure') as stdout, "
            "patch.object(sys.stderr, 'reconfigure') as stderr:\n"
            "    import render.pipeline\n"
            "    assert not any(mock.called for mock in (load, stdout, stderr))\n"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((result.stdout, result.stderr), ("", ""))

    def test_default_quota_accounting_uses_temporary_storage(self):
        from shared import api_budget

        production_file = context._SRC.parent / "data" / ".api_usage.json"
        self.assertNotEqual(api_budget.USAGE_FILE.resolve(), production_file)
        before = production_file.read_bytes() if production_file.exists() else None
        api_budget.record_youtube_units(1)
        self.assertTrue(api_budget.USAGE_FILE.is_file())
        self.assertEqual(
            production_file.read_bytes() if production_file.exists() else None, before,
        )

    def test_offline_guard_blocks_dns_lookup(self):
        self.addCleanup(context.clear_network_leaks)
        context.clear_network_leaks()
        with self.assertRaises(RuntimeError):
            socket.getaddrinfo("example.com", 443)
        self.assertEqual(len(context.NETWORK_LEAKS), 1)
        self.assertIn("socket.getaddrinfo", context.NETWORK_LEAKS[0])
        self.assertIn("example.com", context.NETWORK_LEAKS[0])

    def test_offline_guard_blocks_tcp_connections(self):
        self.addCleanup(context.clear_network_leaks)
        context.clear_network_leaks()
        with self.assertRaises(RuntimeError):
            socket.create_connection(("127.0.0.1", 80))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            with self.assertRaises(RuntimeError):
                sock.connect(("127.0.0.1", 80))
            with self.assertRaises(RuntimeError):
                sock.connect_ex(("127.0.0.1", 80))
        self.assertEqual(len(context.NETWORK_LEAKS), 3)
        self.assertIn("socket.create_connection", context.NETWORK_LEAKS[0])
        self.assertIn("socket.connect(", context.NETWORK_LEAKS[1])
        self.assertIn("socket.connect_ex(", context.NETWORK_LEAKS[2])

    def test_offline_guard_blocks_ytdlp_subprocess(self):
        self.addCleanup(context.clear_network_leaks)
        context.clear_network_leaks()
        with self.assertRaises(RuntimeError):
            subprocess.run([sys.executable, "-m", "yt_dlp", "--version"])
        with self.assertRaises(RuntimeError):
            subprocess.run(["yt-dlp", "--version"])
        self.assertEqual(len(context.NETWORK_LEAKS), 2)
        self.assertTrue(all("subprocess.yt_dlp" in entry for entry in context.NETWORK_LEAKS))

    def test_offline_guard_allows_unconnected_ipv6_socket_and_local_subprocess(self):
        self.addCleanup(context.clear_network_leaks)
        context.clear_network_leaks()
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM):
            pass
        result = subprocess.run(
            [sys.executable, "-c", "print('ok')"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "ok")
        self.assertEqual(context.NETWORK_LEAKS, [])

    def test_offline_guard_install_is_idempotent(self):
        before_getaddrinfo = socket.getaddrinfo
        before_popen = subprocess.Popen
        context._install_offline_network_guard()
        self.assertIs(socket.getaddrinfo, before_getaddrinfo)
        self.assertIs(subprocess.Popen, before_popen)
