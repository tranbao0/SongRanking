import contextlib
import http.client
import io
import json
import logging
import os
import stat
import tempfile
import types
import unittest
import urllib.parse
import wsgiref.util
import webbrowser
from contextlib import ExitStack
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

from . import context  # noqa: F401 - puts src/ on sys.path

import run
from shared import api_budget, config, shutdown, youtube_upload


def _make_http_error(status: int, reason: str = "Error", content: bytes = b"{}"):
    from googleapiclient.errors import HttpError

    resp = types.SimpleNamespace(status=status, reason=reason)
    return HttpError(resp, content)


class _FakeStream:
    def __init__(self):
        self.closed = False
        self.close_calls = 0

    def close(self):
        self.closed = True
        self.close_calls += 1


class _FakeMediaFileUpload:
    instances = []

    def __init__(self, filename, mimetype=None, chunksize=None, resumable=False):
        self.filename = filename
        self.mimetype = mimetype
        self.chunksize = chunksize
        self.resumable = resumable
        self._stream = _FakeStream()
        self.__class__.instances.append(self)

    def stream(self):
        return self._stream


class _FakeStatus:
    def __init__(self, fraction: float):
        self._fraction = fraction

    def progress(self) -> float:
        return self._fraction


class ConfigPathsTest(unittest.TestCase):
    def test_default_user_config_dir_and_credential_paths_have_no_side_effects(self):
        with tempfile.TemporaryDirectory() as fake_home:
            home_path = Path(fake_home)
            env = {k: v for k, v in os.environ.items() if k != "SONGRANKING_CONFIG_DIR"}
            with mock.patch.dict(os.environ, env, clear=True), \
                 mock.patch.object(Path, "home", return_value=home_path):
                cfg_dir = config.user_config_dir()
                secret_path = config.youtube_client_secret_path()
                token_path = config.youtube_token_path()

            expected_dir = home_path / ".config" / "SongRanking"
            self.assertEqual(cfg_dir, expected_dir)
            self.assertEqual(secret_path, expected_dir / "client_secret.json")
            self.assertEqual(token_path, expected_dir / "youtube_token.json")
            self.assertFalse(expected_dir.exists())

    def test_songranking_config_dir_override_and_tilde_expansion(self):
        with tempfile.TemporaryDirectory() as fake_home:
            with mock.patch.dict(
                os.environ,
                {"SONGRANKING_CONFIG_DIR": "  ~/custom-songranking-cfg  "},
                clear=False,
            ), mock.patch.object(Path, "home", return_value=Path(fake_home)), \
               mock.patch.dict(os.environ, {"HOME": fake_home}, clear=False):
                cfg_dir = config.user_config_dir()
                self.assertEqual(cfg_dir, Path(fake_home) / "custom-songranking-cfg")
                self.assertEqual(
                    config.youtube_client_secret_path(),
                    Path(fake_home) / "custom-songranking-cfg" / "client_secret.json",
                )
                self.assertEqual(
                    config.youtube_token_path(),
                    Path(fake_home) / "custom-songranking-cfg" / "youtube_token.json",
                )
                self.assertFalse(cfg_dir.exists())

    def test_whitespace_only_override_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as fake_home:
            with mock.patch.dict(os.environ, {"SONGRANKING_CONFIG_DIR": "   "}, clear=False), \
                 mock.patch.object(Path, "home", return_value=Path(fake_home)):
                self.assertEqual(
                    config.user_config_dir(),
                    Path(fake_home) / ".config" / "SongRanking",
                )


class CredentialSecurityTest(unittest.TestCase):
    def test_repo_local_paths_and_symlinks_are_refused(self):
        with tempfile.TemporaryDirectory() as outside:
            outside_dir = Path(outside)
            inside_direct = config.REPO_ROOT / "data" / "client_secret.json"
            with self.assertRaises(ValueError):
                youtube_upload._assert_outside_repo(inside_direct)

            rel_cwd = config.REPO_ROOT
            prev_cwd = os.getcwd()
            try:
                os.chdir(rel_cwd)
                with self.assertRaises(ValueError):
                    youtube_upload._assert_outside_repo(Path("data/youtube_token.json"))
            finally:
                os.chdir(prev_cwd)

            if os.name == "posix":
                symlink_into_repo = outside_dir / "link_to_repo"
                symlink_into_repo.symlink_to(config.REPO_ROOT / "data")
                with self.assertRaises(ValueError):
                    youtube_upload._assert_outside_repo(symlink_into_repo / "token.json")

                with mock.patch.dict(
                    os.environ,
                    {"SONGRANKING_CONFIG_DIR": str(symlink_into_repo)},
                    clear=False,
                ):
                    with self.assertRaises(ValueError):
                        youtube_upload.get_authenticated_service()

                with self.assertRaises(ValueError):
                    youtube_upload._ensure_owner_only_dir(config.REPO_ROOT / "should_not_create")
                self.assertFalse((config.REPO_ROOT / "should_not_create").exists())

    def test_posix_directory_and_file_permission_tightening_and_atomic_save(self):
        if os.name != "posix":
            self.skipTest("POSIX permission bits only apply on POSIX hosts")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg_dir = base / "cfg"
            created = youtube_upload._ensure_owner_only_dir(cfg_dir)
            self.assertEqual(created, cfg_dir.resolve())
            self.assertEqual(stat.S_IMODE(cfg_dir.stat().st_mode), 0o700)

            os.chmod(cfg_dir, 0o755)
            youtube_upload._ensure_owner_only_dir(cfg_dir)
            self.assertEqual(stat.S_IMODE(cfg_dir.stat().st_mode), 0o700)

            secret_file = cfg_dir / "client_secret.json"
            secret_file.write_text('{"installed": {}}', encoding="utf-8")
            os.chmod(secret_file, 0o644)
            youtube_upload._tighten_file_permissions(secret_file)
            self.assertEqual(stat.S_IMODE(secret_file.stat().st_mode), 0o600)

            token_file = cfg_dir / "youtube_token.json"
            youtube_upload._save_token_atomic(token_file, '{"token": "ok"}')
            self.assertEqual(token_file.read_text(encoding="utf-8"), '{"token": "ok"}')
            self.assertEqual(stat.S_IMODE(token_file.stat().st_mode), 0o600)
            self.assertEqual(sorted(p.name for p in cfg_dir.iterdir()), [
                "client_secret.json",
                "youtube_token.json",
            ])

    def test_atomic_save_cleans_up_temp_file_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            token_file = cfg_dir / "youtube_token.json"
            youtube_upload._save_token_atomic(token_file, '{"token": "initial"}')

            with mock.patch("os.replace", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    youtube_upload._save_token_atomic(token_file, '{"token": "new"}')

            self.assertEqual(token_file.read_text(encoding="utf-8"), '{"token": "initial"}')
            self.assertEqual([p.name for p in cfg_dir.iterdir()], ["youtube_token.json"])

    def test_permission_helpers_are_noop_on_non_posix(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            cfg_dir.mkdir()
            target = cfg_dir / "token.json"
            target.write_text("{}", encoding="utf-8")
            with mock.patch.object(youtube_upload, "_is_posix", return_value=False), \
                 mock.patch.object(youtube_upload.os, "chmod") as chmod_mock:
                youtube_upload._ensure_owner_only_dir(cfg_dir)
                youtube_upload._tighten_file_permissions(target)
                youtube_upload._save_token_atomic(target, '{"token": "win"}')
                chmod_mock.assert_not_called()
            self.assertEqual(target.read_text(encoding="utf-8"), '{"token": "win"}')


class OAuthLifecycleTest(unittest.TestCase):
    def test_valid_cached_token_skips_browser_flow_and_tightens_mode(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = Path(tmp)
            stack.enter_context(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
            secret = cfg / "client_secret.json"
            token = cfg / "youtube_token.json"
            token.write_text('{"token": "cached-secret-value"}', encoding="utf-8")
            if os.name == "posix":
                os.chmod(token, 0o644)

            fake_creds = mock.MagicMock(valid=True, expired=False, refresh_token="r1")
            fake_service = object()
            with mock.patch("google.oauth2.credentials.Credentials.from_authorized_user_info",
                            return_value=fake_creds) as from_info, \
                 mock.patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file") as flow_cls, \
                 mock.patch("googleapiclient.discovery.build", return_value=fake_service) as build_fn:
                svc = youtube_upload.get_authenticated_service(
                    client_secret_path=secret, token_path=token,
                )

            self.assertIs(svc, fake_service)
            from_info.assert_called_once_with({"token": "cached-secret-value"})
            flow_cls.assert_not_called()
            build_fn.assert_called_once_with("youtube", "v3", credentials=fake_creds)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(token.stat().st_mode), 0o600)

    def test_expired_token_refreshes_and_saves_atomically(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = Path(tmp)
            stack.enter_context(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
            secret = cfg / "client_secret.json"
            token = cfg / "youtube_token.json"
            token.write_text('{"token": "old"}', encoding="utf-8")

            fake_creds = mock.MagicMock()
            fake_creds.valid = False
            fake_creds.expired = True
            fake_creds.refresh_token = "refresh-token-123"
            fake_creds.to_json.return_value = '{"token": "refreshed", "refresh_token": "refresh-token-123"}'

            def _do_refresh(_req):
                fake_creds.valid = True

            fake_creds.refresh.side_effect = _do_refresh
            fake_service = object()

            with mock.patch("google.oauth2.credentials.Credentials.from_authorized_user_info",
                            return_value=fake_creds), \
                 mock.patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file") as flow_cls, \
                 mock.patch("googleapiclient.discovery.build", return_value=fake_service):
                svc = youtube_upload.get_authenticated_service(
                    client_secret_path=secret, token_path=token,
                )

            self.assertIs(svc, fake_service)
            fake_creds.refresh.assert_called_once()
            flow_cls.assert_not_called()
            self.assertIn("refreshed", token.read_text(encoding="utf-8"))

    def test_refresh_error_removes_stale_token_and_runs_interactive_flow_once(self):
        from google.auth.exceptions import RefreshError

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = Path(tmp)
            stack.enter_context(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
            secret = cfg / "client_secret.json"
            token = cfg / "youtube_token.json"
            secret.write_text('{"installed": {"client_secret": "SUPER_SECRET_XYZ"}}', encoding="utf-8")
            token.write_text('{"refresh_token": "REVOKED_TOKEN_999"}', encoding="utf-8")
            if os.name == "posix":
                os.chmod(secret, 0o644)

            stale_creds = mock.MagicMock(valid=False, expired=True, refresh_token="REVOKED_TOKEN_999")
            stale_creds.refresh.side_effect = RefreshError("invalid_grant")

            fresh_creds = mock.MagicMock(valid=True)
            fresh_creds.to_json.return_value = '{"token": "fresh-access", "refresh_token": "fresh-refresh"}'
            fake_flow = mock.MagicMock()
            fake_flow.run_local_server.return_value = fresh_creds
            fake_service = object()

            stdout = io.StringIO()
            stderr = io.StringIO()
            with mock.patch("google.oauth2.credentials.Credentials.from_authorized_user_info",
                            return_value=stale_creds), \
                 mock.patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file",
                            return_value=fake_flow) as from_secret, \
                 mock.patch("googleapiclient.discovery.build", return_value=fake_service), \
                 contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                svc = youtube_upload.get_authenticated_service(
                    client_secret_path=secret, token_path=token,
                )

            self.assertIs(svc, fake_service)
            stale_creds.refresh.assert_called_once()
            from_secret.assert_called_once_with(str(secret.resolve()), youtube_upload.SCOPES)
            fake_flow.run_local_server.assert_called_once_with(
                host="127.0.0.1",
                port=0,
                open_browser=False,
                authorization_prompt_message=None,
                timeout_seconds=youtube_upload._OAUTH_TIMEOUT_SECONDS,
                success_message=youtube_upload._OAUTH_SUCCESS_MESSAGE,
            )
            self.assertEqual(token.read_text(encoding="utf-8"), fresh_creds.to_json.return_value)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(secret.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(token.stat().st_mode), 0o600)
            combined_out = stdout.getvalue() + stderr.getvalue()
            self.assertNotIn("SUPER_SECRET_XYZ", combined_out)
            self.assertNotIn("REVOKED_TOKEN_999", combined_out)
            self.assertNotIn("fresh-refresh", combined_out)

    def test_corrupt_token_is_removed_and_falls_back_without_leaking_contents(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = Path(tmp)
            stack.enter_context(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
            secret = cfg / "client_secret.json"
            token = cfg / "youtube_token.json"
            secret.write_text('{"installed": {"client_secret": "SECRET_ABC"}}', encoding="utf-8")
            token.write_text('{"refresh_token": "LEAK_GUARD_TRUNCATED', encoding="utf-8")

            fresh_creds = mock.MagicMock(valid=True)
            fresh_creds.to_json.return_value = '{"token": "rebuilt"}'
            fake_flow = mock.MagicMock()
            fake_flow.run_local_server.return_value = fresh_creds
            fake_service = object()

            stdout = io.StringIO()
            stderr = io.StringIO()
            with mock.patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file",
                            return_value=fake_flow), \
                 mock.patch("googleapiclient.discovery.build", return_value=fake_service), \
                 contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                svc = youtube_upload.get_authenticated_service(
                    client_secret_path=secret, token_path=token,
                )

            self.assertIs(svc, fake_service)
            fake_flow.run_local_server.assert_called_once_with(
                host="127.0.0.1",
                port=0,
                open_browser=False,
                authorization_prompt_message=None,
                timeout_seconds=youtube_upload._OAUTH_TIMEOUT_SECONDS,
                success_message=youtube_upload._OAUTH_SUCCESS_MESSAGE,
            )
            self.assertEqual(token.read_text(encoding="utf-8"), '{"token": "rebuilt"}')
            combined_out = stdout.getvalue() + stderr.getvalue()
            self.assertNotIn("LEAK_GUARD_TRUNCATED", combined_out)
            self.assertNotIn("SECRET_ABC", combined_out)

    def test_missing_client_secret_raises_clear_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = Path(tmp)
            stack.enter_context(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
            secret = cfg / "client_secret.json"
            token = cfg / "youtube_token.json"
            with self.assertRaises(FileNotFoundError) as ctx:
                youtube_upload.get_authenticated_service(
                    client_secret_path=secret, token_path=token,
                )
            msg = str(ctx.exception)
            self.assertIn(str(secret.resolve()), msg)
            self.assertIn("client_secret.json", msg)

    def test_cached_auth_tightens_loose_config_directory_permissions(self):
        if os.name != "posix":
            self.skipTest("POSIX permission bits only apply on POSIX hosts")

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = Path(tmp) / "loose_cfg"
            stack.enter_context(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
            cfg.mkdir()
            os.chmod(cfg, 0o777)
            secret = cfg / "client_secret.json"
            token = cfg / "youtube_token.json"
            token.write_text('{"token": "cached"}', encoding="utf-8")
            os.chmod(token, 0o644)

            fake_creds = mock.MagicMock(valid=True, expired=False, refresh_token="r1")
            fake_service = object()
            with mock.patch("google.oauth2.credentials.Credentials.from_authorized_user_info",
                            return_value=fake_creds), \
                 mock.patch("google.oauth2.credentials.Credentials.from_authorized_user_file",
                            return_value=fake_creds), \
                 mock.patch("googleapiclient.discovery.build", return_value=fake_service):
                svc = youtube_upload.get_authenticated_service(
                    client_secret_path=secret, token_path=token,
                )

            self.assertIs(svc, fake_service)
            self.assertEqual(stat.S_IMODE(cfg.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(token.stat().st_mode), 0o600)

    def test_non_object_json_token_falls_back_cleanly_to_interactive_flow(self):
        for payload in ("null", "[]", "123", '"just-a-string"'):
            with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                cfg = Path(tmp)
                stack.enter_context(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
                secret = cfg / "client_secret.json"
                token = cfg / "youtube_token.json"
                secret.write_text('{"installed": {"client_id": "cid", "client_secret": "csec"}}', encoding="utf-8")
                token.write_text(payload, encoding="utf-8")

                fresh_creds = mock.MagicMock(valid=True)
                fresh_creds.to_json.return_value = '{"token": "fresh"}'
                fake_flow = mock.MagicMock()
                fake_flow.run_local_server.return_value = fresh_creds
                fake_service = object()

                with mock.patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file",
                                return_value=fake_flow), \
                     mock.patch("googleapiclient.discovery.build", return_value=fake_service):
                    svc = youtube_upload.get_authenticated_service(
                        client_secret_path=secret, token_path=token,
                    )

                self.assertIs(svc, fake_service)
                fake_flow.run_local_server.assert_called_once()
                self.assertEqual(token.read_text(encoding="utf-8"), '{"token": "fresh"}')

    def test_first_sign_in_prints_link_and_times_out_without_browser(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = Path(tmp) / "cfg"
            cfg.mkdir()
            secret = cfg / "client_secret.json"
            secret.write_text(json.dumps({
                "installed": {
                    "client_id": "test-client.apps.googleusercontent.com",
                    "client_secret": "test-private-secret",
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "redirect_uris": ["http://localhost"],
                }
            }), encoding="utf-8")
            video = Path(tmp) / "video.mp4"
            video.write_bytes(b"video")
            server = mock.MagicMock(server_port=8123)

            stack.enter_context(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
            stack.enter_context(mock.patch("sys.argv", ["run.py", "upload", str(video), "--title", "Test"]))
            stack.enter_context(mock.patch.object(config, "load_env"))
            stack.enter_context(mock.patch.object(config, "configure_console"))
            stack.enter_context(mock.patch("wsgiref.simple_server.make_server", return_value=server))
            browser = stack.enter_context(mock.patch("webbrowser.get", side_effect=webbrowser.Error("no browser")))
            fetch = stack.enter_context(mock.patch("google_auth_oauthlib.flow.InstalledAppFlow.fetch_token"))
            stdout = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stderr = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

            with self.assertRaises(SystemExit) as result:
                run.main()

            self.assertEqual(result.exception.code, 1)
            self.assertIn("Windows browser", stderr.getvalue())
            self.assertIn("https://accounts.google.com/o/oauth2/auth?", stderr.getvalue())
            self.assertIn("timed out", stderr.getvalue().lower())
            self.assertNotIn("test-private-secret", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")
            browser.assert_called_once()
            self.assertGreater(server.timeout, 0)
            server.handle_request.assert_called_once()
            server.server_close.assert_called_once()
            fetch.assert_not_called()
            self.assertFalse((cfg / "youtube_token.json").exists())

    @unittest.skipUnless(os.name == "posix", "Requires POSIX permissions")
    def test_client_secret_permissions_only_change_in_config_directory(self):
        for external in (False, True):
            with self.subTest(external=external), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                cfg = Path(tmp) / "cfg"
                downloads = Path(tmp) / "Downloads"
                for directory in (cfg, downloads):
                    directory.mkdir()
                    directory.chmod(0o755)

                secret = (downloads if external else cfg) / "client_secret.json"
                secret.write_text('{"installed": {}}', encoding="utf-8")
                secret.chmod(0o644)
                token = cfg / "youtube_token.json"
                token.write_text('{"token": "cached"}', encoding="utf-8")
                token.chmod(0o644)

                fresh_creds = mock.MagicMock(valid=True)
                fresh_creds.to_json.return_value = '{"token": "fresh"}'
                fake_flow = mock.MagicMock()
                fake_flow.run_local_server.return_value = fresh_creds
                stack.enter_context(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
                stack.enter_context(mock.patch(
                    "google.oauth2.credentials.Credentials.from_authorized_user_info",
                    return_value=mock.MagicMock(valid=not external, expired=False),
                ))
                from_secret = stack.enter_context(mock.patch(
                    "google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file",
                    return_value=fake_flow,
                ))
                stack.enter_context(mock.patch("googleapiclient.discovery.build"))
                youtube_upload.get_authenticated_service(client_secret_path=secret)

                self.assertEqual(stat.S_IMODE(cfg.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(token.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(downloads.stat().st_mode), 0o755)
                self.assertEqual(stat.S_IMODE(secret.stat().st_mode), 0o644 if external else 0o600)
                if external:
                    from_secret.assert_called_once_with(str(secret.resolve()), youtube_upload.SCOPES)
                else:
                    from_secret.assert_not_called()

    def test_interactive_sign_in_prints_only_the_link_and_suppresses_callback_logs(self):
        from google_auth_oauthlib import flow

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = Path(tmp)
            secret = cfg / "client_secret.json"
            secret.write_text(json.dumps({
                "installed": {
                    "client_id": "test-client.apps.googleusercontent.com",
                    "client_secret": "test-private-secret",
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "redirect_uris": ["http://localhost"],
                }
            }), encoding="utf-8")
            stack.enter_context(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
            server = mock.MagicMock(server_port=8123)
            browser = mock.MagicMock()
            auth_code = "test-private-code"

            def make_server(host, port, app, *, server_class, handler_class):
                def handle_request():
                    url = browser.open.call_args.args[0]
                    query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
                    callback = urllib.parse.urlencode({"state": query["state"][0], "code": auth_code})
                    environ = {"HTTP_HOST": f"{host}:{server.server_port}", "QUERY_STRING": callback}
                    wsgiref.util.setup_testing_defaults(environ)
                    handler_class.log_message(None, "GET /?%s", callback)
                    app(environ, mock.Mock())

                server.handle_request.side_effect = handle_request
                return server

            fresh_creds = mock.MagicMock(valid=True)
            fresh_creds.to_json.return_value = '{"token": "test-access-token", "refresh_token": "test-refresh-token"}'
            fake_service = object()
            logger = logging.getLogger("google_auth_oauthlib.flow")
            previous_level = logger.level
            log_stream = io.StringIO()
            log_handler = logging.StreamHandler(log_stream)
            logger.addHandler(log_handler)
            logger.setLevel(logging.INFO)
            stack.callback(logger.removeHandler, log_handler)
            stack.callback(logger.setLevel, previous_level)

            stack.enter_context(mock.patch("wsgiref.simple_server.make_server", side_effect=make_server))
            stack.enter_context(mock.patch("webbrowser.get", return_value=browser))
            fetch = stack.enter_context(mock.patch.object(flow.InstalledAppFlow, "fetch_token"))
            stack.enter_context(mock.patch.object(
                flow.InstalledAppFlow, "credentials", new_callable=mock.PropertyMock, return_value=fresh_creds,
            ))
            stack.enter_context(mock.patch("googleapiclient.discovery.build", return_value=fake_service))
            stdout = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stderr = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

            self.assertIs(youtube_upload.get_authenticated_service(), fake_service)

            self.assertEqual(logger.level, logging.INFO)
            browser.open.assert_called_once()
            self.assertIn(auth_code, fetch.call_args.kwargs["authorization_response"])
            self.assertIn("client_id=test-client.apps.googleusercontent.com", stderr.getvalue())
            self.assertIn(browser.open.call_args.args[0], stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(log_stream.getvalue(), "")
            for value in ("test-private-secret", auth_code, "test-access-token", "test-refresh-token"):
                self.assertNotIn(value, stderr.getvalue())


class ValidationTest(unittest.TestCase):
    def test_validate_video_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            missing = base / "missing.mp4"
            with self.assertRaises(FileNotFoundError):
                youtube_upload.validate_video_file(missing)

            with self.assertRaises(ValueError):
                youtube_upload.validate_video_file(base)

            empty = base / "empty.mp4"
            empty.write_bytes(b"")
            with self.assertRaises(ValueError):
                youtube_upload.validate_video_file(empty)

            valid = base / "video.mp4"
            valid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            self.assertEqual(youtube_upload.validate_video_file(valid), valid)

    def test_validate_title(self):
        self.assertEqual(youtube_upload.validate_title("  Valid Title  "), "Valid Title")
        self.assertEqual(youtube_upload.validate_title("a" * 100), "a" * 100)
        for bad in ("", "   ", "a" * 101, "Bad <tag>", "Bad > bracket"):
            with self.assertRaises(ValueError):
                youtube_upload.validate_title(bad)

    def test_validate_manual_description(self):
        self.assertEqual(
            youtube_upload.validate_manual_description("Line 1\r\nLine 2\rLine 3   \n\n"),
            "Line 1\nLine 2\nLine 3",
        )
        self.assertEqual(youtube_upload.validate_manual_description("a" * 5000), "a" * 5000)
        with self.assertRaises(ValueError):
            youtube_upload.validate_manual_description("hello <world>")
        with self.assertRaises(ValueError):
            youtube_upload.validate_manual_description("hello > world")
        with self.assertRaises(ValueError):
            youtube_upload.validate_manual_description("a" * 5001)
        # Korean characters are 3 UTF-8 bytes each: 1667 * 3 = 5001 bytes.
        with self.assertRaises(ValueError):
            youtube_upload.validate_manual_description("가" * 1667)

    def test_parse_tags(self):
        self.assertEqual(youtube_upload.parse_tags(None), [])
        self.assertEqual(
            youtube_upload.parse_tags("kpop,  New Kpop , KPOP, , music video "),
            ["kpop", "New Kpop", "music video"],
        )
        self.assertEqual(
            youtube_upload.parse_tags(["kpop, new", "NEW, charts"]),
            ["kpop", "new", "charts"],
        )
        with self.assertRaises(ValueError):
            youtube_upload.parse_tags("kpop, <bad>")
        with self.assertRaises(ValueError):
            youtube_upload.parse_tags("kpop, bad>")

        # Multi-word tag adds 2 quote characters; 498 chars + 2 quotes = 500 is allowed.
        exact_500 = "a" * 200 + " " + "b" * 297
        self.assertEqual(youtube_upload.parse_tags(exact_500), [exact_500])
        over_500 = "a" * 200 + " " + "b" * 298
        with self.assertRaises(ValueError):
            youtube_upload.parse_tags(over_500)

    def test_validate_category_id(self):
        self.assertEqual(youtube_upload.validate_category_id(" 10 "), "10")
        for bad in ("", "   ", "music", "10a", "-1", "١٠", "²"):
            with self.assertRaises(ValueError):
                youtube_upload.validate_category_id(bad)

    def test_publish_at_and_privacy_schedule(self):
        fixed_now = datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(
            youtube_upload.normalize_publish_at("2026-12-06T15:30:00Z", now=fixed_now),
            "2026-12-06T15:30:00Z",
        )
        self.assertEqual(
            youtube_upload.normalize_publish_at("2026-12-06T18:00:00+09:00", now=fixed_now),
            "2026-12-06T09:00:00Z",
        )
        self.assertEqual(
            youtube_upload.normalize_publish_at("2026-12-05T05:00:00-08:00", now=fixed_now),
            "2026-12-05T13:00:00Z",
        )
        # Naive datetime rejected.
        with self.assertRaises(ValueError):
            youtube_upload.normalize_publish_at("2026-12-06T15:30:00", now=fixed_now)
        # Past or equal timestamp rejected.
        with self.assertRaises(ValueError):
            youtube_upload.normalize_publish_at("2026-12-05T10:00:00Z", now=fixed_now)
        with self.assertRaises(ValueError):
            youtube_upload.normalize_publish_at("2026-12-04T10:00:00Z", now=fixed_now)

        privacy, publish_at, notices = youtube_upload.resolve_privacy_and_schedule(
            "unlisted", "2026-12-06T12:00:00Z", now=fixed_now,
        )
        self.assertEqual(privacy, "private")
        self.assertEqual(publish_at, "2026-12-06T12:00:00Z")
        self.assertEqual(len(notices), 1)
        self.assertIn("private", notices[0])

        privacy_pub, _, notices_pub = youtube_upload.resolve_privacy_and_schedule(
            "public", "2026-12-06T12:00:00Z", now=fixed_now,
        )
        self.assertEqual(privacy_pub, "private")
        self.assertEqual(len(notices_pub), 1)

        privacy_priv, _, notices_priv = youtube_upload.resolve_privacy_and_schedule(
            "private", "2026-12-06T12:00:00Z", now=fixed_now,
        )
        self.assertEqual(privacy_priv, "private")
        self.assertEqual(notices_priv, [])

        with self.assertRaises(ValueError):
            youtube_upload.resolve_privacy_and_schedule("secret")


class TracklistAndInferenceTest(unittest.TestCase):
    def test_format_chapter_timestamp(self):
        self.assertEqual(youtube_upload.format_chapter_timestamp(0.0), "0:00")
        self.assertEqual(youtube_upload.format_chapter_timestamp(59.9), "0:59")
        self.assertEqual(youtube_upload.format_chapter_timestamp(806.4), "13:26")
        self.assertEqual(youtube_upload.format_chapter_timestamp(3600.0), "1:00:00")
        self.assertEqual(youtube_upload.format_chapter_timestamp(3665.8), "1:01:05")

    def test_infer_chart_settings_explicit_and_auto_and_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            charts_dir = root / "charts"
            templates_dir = root / "templates"
            charts_dir.mkdir()
            templates_dir.mkdir()

            default_style = templates_dir / "style.json"
            default_style.write_text(json.dumps({"transition": {"duration": 0.6}}), encoding="utf-8")
            shorts_style = templates_dir / "style_shorts.json"
            shorts_style.write_text(
                json.dumps({"layout": "vertical_stack", "transition": {"duration": 0.4}}), encoding="utf-8",
            )

            charts_yaml = root / "charts.yaml"
            charts_yaml.write_text(
                "- name: unranked_week\n"
                "  ranked: false\n"
                "- name: custom_shorts\n"
                "  ranked: true\n"
                "  description_links: true\n"
                "  clip_duration: 12.5\n"
                "  style: style_shorts\n",
                encoding="utf-8",
            )

            csv_auto = charts_dir / "unranked_week.csv"
            csv_auto.write_text("rank,title,artist\n1,Song,Artist\n", encoding="utf-8")
            auto = youtube_upload.infer_chart_settings(
                csv_auto,
                charts_file=charts_yaml,
                templates_dir=templates_dir,
                style_file=default_style,
                charts_dir=charts_dir,
            )
            self.assertEqual(auto, {
                "chart_name": "unranked_week",
                "ranked": False,
                "description_links": False,
                "clip_duration": 15.0,
                "overlap": 0.6,
                "playback_order": "reverse",
                "intro": False,
                "vertical": False,
            })

            explicit = youtube_upload.infer_chart_settings(
                root / "elsewhere.csv",
                chart_name="custom_shorts",
                charts_file=charts_yaml,
                templates_dir=templates_dir,
                style_file=default_style,
                charts_dir=charts_dir,
            )
            self.assertEqual(explicit, {
                "chart_name": "custom_shorts",
                "ranked": True,
                "description_links": True,
                "clip_duration": 12.5,
                "overlap": 0.4,
                "playback_order": "reverse",
                "intro": True,
                "vertical": True,
            })

            # Unknown CSV outside CHARTS_DIR falls back gracefully.
            fallback = youtube_upload.infer_chart_settings(
                root / "other.csv",
                charts_file=charts_yaml,
                templates_dir=templates_dir,
                style_file=default_style,
                charts_dir=charts_dir,
            )
            self.assertEqual(fallback, {
                "chart_name": None,
                "ranked": True,
                "description_links": False,
                "clip_duration": 15.0,
                "overlap": 0.6,
                "playback_order": "reverse",
                "intro": False,
                "vertical": False,
            })

            # Explicit unknown chart_name raises ValueError.
            with self.assertRaises(ValueError):
                youtube_upload.infer_chart_settings(
                    csv_auto,
                    chart_name="does_not_exist",
                    charts_file=charts_yaml,
                    templates_dir=templates_dir,
                    style_file=default_style,
                    charts_dir=charts_dir,
                )

    def test_build_tracklist_countdown_bom_sanitization_and_duration_clamping(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "chart.csv"
            csv_content = (
                "rank,title,artist,start,end\n"
                '1,"Top <Song>\nLine2","Lead > Artist",10.0,25.0\n'
                '2,"Short Clip","Second Act",1:00,1:10\n'
                '3,"Default Window","Opening Act",,\n'
                ',Unranked History,Old Artist,0,15\n'
                'dropped,Dropped Song,Someone,0,15\n'
            )
            csv_path.write_bytes(b"\xef\xbb\xbf" + csv_content.encode("utf-8"))

            ranked_lines = youtube_upload.build_tracklist_lines(
                csv_path, ranked=True, clip_duration=15.0, overlap=0.6,
            )
            # Order: rank 3 (0:00, len 15 -> +14.4), rank 2 (0:14, len 10 -> +9.4 = 23.8), rank 1 (0:23).
            self.assertEqual(ranked_lines, [
                ("0:00 3. Opening Act - Default Window", None),
                ("0:14 2. Second Act - Short Clip", None),
                ("0:23 1. Lead ) Artist - Top (Song) Line2", None),
            ])

            unranked_lines = youtube_upload.build_tracklist_lines(
                csv_path, ranked=False, clip_duration=15.0, overlap=0.6,
            )
            self.assertEqual(unranked_lines, [
                ("0:00 Opening Act - Default Window", None),
                ("0:14 Second Act - Short Clip", None),
                ("0:23 Lead ) Artist - Top (Song) Line2", None),
            ])

    def test_build_tracklist_rejects_csv_with_no_active_ranked_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "empty.csv"
            csv_path.write_text("rank,title,artist\n,History,Artist\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                youtube_upload.build_tracklist_lines(csv_path)

    def test_playback_order_forward_from_yaml_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            charts_dir = root / "charts"
            templates_dir = root / "templates"
            charts_dir.mkdir()
            templates_dir.mkdir()
            style_file = templates_dir / "style.json"
            style_file.write_text(json.dumps({"transition": {"duration": 0.6}}), encoding="utf-8")
            charts_yaml = root / "charts.yaml"
            charts_yaml.write_text(
                "- name: forward_chart\n"
                "  ranked: true\n"
                "  playback_order: forward\n"
                "- name: bad_order_chart\n"
                "  ranked: true\n"
                "  playback_order: sideways\n",
                encoding="utf-8",
            )
            csv_path = charts_dir / "forward_chart.csv"
            csv_path.write_text(
                "rank,title,artist,start,end\n"
                "1,First Song,Artist One,10,25\n"
                "2,Second Song,Artist Two,20,30\n"
                "3,Third Song,Artist Three,0,15\n",
                encoding="utf-8",
            )

            inferred = youtube_upload.infer_chart_settings(
                csv_path,
                charts_file=charts_yaml,
                templates_dir=templates_dir,
                style_file=style_file,
                charts_dir=charts_dir,
            )
            self.assertEqual(inferred["playback_order"], "forward")

            lines = youtube_upload.build_tracklist_lines(
                csv_path,
                charts_file=charts_yaml,
                templates_dir=templates_dir,
                style_file=style_file,
                charts_dir=charts_dir,
            )
            # Forward order: rank 1 (0:00, len 15 -> +14.4), rank 2 (0:14, len 10 -> +9.4 = 23.8), rank 3 (0:23).
            self.assertEqual(lines, [
                ("0:00 1. Artist One - First Song", None),
                ("0:14 2. Artist Two - Second Song", None),
                ("0:23 3. Artist Three - Third Song", None),
            ])

            explicit_reverse = youtube_upload.build_tracklist_lines(
                csv_path,
                playback_order="reverse",
                charts_file=charts_yaml,
                templates_dir=templates_dir,
                style_file=style_file,
                charts_dir=charts_dir,
            )
            self.assertEqual(explicit_reverse[0], ("0:00 3. Artist Three - Third Song", None))

            with self.assertRaises(ValueError):
                youtube_upload.build_tracklist_lines(csv_path, playback_order="sideways")

            with self.assertRaises(ValueError):
                youtube_upload.infer_chart_settings(
                    csv_path,
                    chart_name="bad_order_chart",
                    charts_file=charts_yaml,
                    templates_dir=templates_dir,
                    style_file=style_file,
                    charts_dir=charts_dir,
                )

    def test_compose_description_truncates_whole_lines_within_5000_utf8_bytes(self):
        base = "Weekly compilation."
        # Each line contains multi-byte Korean characters.
        lines = [f"{i}:00 아티스트{i} - 노래제목{i:03d} " + ("가" * 20) for i in range(120)]
        entries = [(line, None) for line in lines]
        desc, kept, truncated, omitted_links = youtube_upload.compose_description(base, entries, max_bytes=5000)

        self.assertGreater(kept, 0)
        self.assertGreater(truncated, 0)
        self.assertEqual(kept + truncated, len(lines))
        self.assertEqual(omitted_links, 0)
        self.assertLessEqual(len(desc.encode("utf-8")), 5000)
        self.assertTrue(desc.startswith(base + "\n\n"))
        emitted_lines = desc.split("\n\n", 1)[1].splitlines()
        self.assertEqual(emitted_lines, lines[:kept])
        # Adding the next whole line must exceed 5000 UTF-8 bytes.
        next_candidate = desc + "\n" + lines[kept]
        self.assertGreater(len(next_candidate.encode("utf-8")), 5000)

    def test_released_today_description_links_each_song_in_playback_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "kpop_released_today.csv"
            csv_path.write_text(
                "rank,title,artist,url\n" + "".join(
                    f"{rank},Song {rank},Artist {rank},https://www.youtube.com/watch?v=abcdefghij{rank}\n"
                    for rank in range(6, 0, -1)
                ),
                encoding="utf-8",
            )
            entries = youtube_upload.build_tracklist_lines(csv_path, charts_dir=csv_path.parent)
            description, kept, truncated, omitted_links = youtube_upload.compose_description("New releases.", entries)

        self.assertEqual(description.splitlines(), [
            "New releases.",
            "",
            "0:00 Artist 1 - Song 1",
            "https://youtu.be/abcdefghij1",
            "0:08 Artist 2 - Song 2",
            "https://youtu.be/abcdefghij2",
            "0:17 Artist 3 - Song 3",
            "https://youtu.be/abcdefghij3",
            "0:25 Artist 4 - Song 4",
            "https://youtu.be/abcdefghij4",
            "0:34 Artist 5 - Song 5",
            "https://youtu.be/abcdefghij5",
            "0:43 Artist 6 - Song 6",
            "https://youtu.be/abcdefghij6",
        ])
        self.assertEqual((kept, truncated, omitted_links), (6, 0, 0))

    def test_ranking_descriptions_keep_chapters_without_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "kpop_alltime.csv"
            csv_path.write_text(
                "rank,title,artist,url\n"
                "1,Song One,Artist A,https://www.youtube.com/watch?v=abcdefghij1\n"
                "2,Song Two,Artist B,https://youtu.be/abcdefghij2\n",
                encoding="utf-8",
            )
            for chart_name in ("kpop_alltime", "kpop_weekly_gainers", "kpop_top_year", "jpop_alltime"):
                with self.subTest(chart_name=chart_name):
                    body, _ = youtube_upload.build_video_body(
                        title="Top songs",
                        description="Top songs.",
                        tracklist_csv=csv_path,
                        chart_name=chart_name,
                    )
                    self.assertEqual(
                        body["snippet"]["description"].encode("utf-8"),
                        b"Top songs.\n\n0:00 2. Artist B - Song Two\n0:14 1. Artist A - Song One",
                    )

    def test_release_description_normalizes_links_and_skips_invalid_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "releases.csv"
            csv_path.write_text(
                "rank,title,artist,url\n"
                "5,Watch,Artist,https://www.youtube.com/watch?feature=share&v=Abcde-_0123&t=20s\n"
                "4,Short link,Artist,https://youtu.be/zyxwvutsrq0?si=sample\n"
                "3,Long ID,Artist,https://www.youtube.com/watch?v=abcdefghij12\n"
                "2,Other site,Artist,https://example.com/watch?v=abcdefghij2\n"
                "1,Missing link,Artist,\n",
                encoding="utf-8",
            )
            for chart_name in ("kpop_newest", "kpop_new_week", "jpop_newest"):
                with self.subTest(chart_name=chart_name):
                    body, info = youtube_upload.build_video_body(
                        title="New releases", tracklist_csv=csv_path, chart_name=chart_name,
                    )
                    desc = body["snippet"]["description"]
                    intro = youtube_upload.default_chart_description_intro(chart_name)
                    opener, _, rest = desc.partition("\n\n")
                    self.assertTrue(opener.startswith("New releases from #Artist. These "))
                    if intro:
                        self.assertTrue(rest.startswith(intro + "\n\n"))
                        lines = rest.split("\n\n", 1)[1].splitlines()
                    else:
                        lines = rest.splitlines()
                    self.assertEqual(lines[1], "https://youtu.be/Abcde-_0123")
                    self.assertEqual(lines[3], "https://youtu.be/zyxwvutsrq0")
                    self.assertEqual(
                        [line.split("Artist - ", 1)[1] for line in lines if "Artist - " in line],
                        ["Watch", "Short link", "Long ID", "Other site", "Missing link"],
                    )
                    self.assertEqual(len(lines), 7)
                    self.assertEqual(info["chapter_count"], 5)
                    self.assertEqual(info["notices"], [])

    def _write_weekly_tracklist(self, csv_path):
        csv_path.write_text(
            "rank,title,artist,url\n" + "".join(
                f"{rank},노래제 S{rank:03d},아티스 A{rank:03d},https://youtu.be/abcdefgh{rank:03d}\n"
                for rank in range(100, 0, -1)
            ),
            encoding="utf-8",
        )

    def test_compose_description_keeps_every_chapter_and_a_prefix_of_links(self):
        base = "Weekly releases."
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "releases.csv"
            self._write_weekly_tracklist(csv_path)
            entries = youtube_upload.build_tracklist_lines(csv_path, chart_name="kpop_new_week")
            description, kept, truncated, omitted_links = youtube_upload.compose_description(base, entries)

        self.assertEqual((kept, truncated), (100, 0))
        self.assertLessEqual(len(description.encode("utf-8")), 5000)
        prefix, _, tracklist = description.partition("\n\n")
        self.assertEqual(prefix, base)
        lines = tracklist.splitlines()
        chapters = [line for line in lines if not line.startswith("https://youtu.be/")]
        ranks = range(100, 0, -1)
        self.assertEqual(
            [chapter.split(" ", 1)[1] for chapter in chapters],
            [f"아티스 A{rank:03d} - 노래제 S{rank:03d}" for rank in ranks],
        )

        links = [f"https://youtu.be/abcdefgh{rank:03d}" for rank in ranks]
        link_count = len(lines) - len(chapters)
        self.assertGreater(link_count, 0)
        self.assertLess(link_count, 100)
        self.assertEqual(omitted_links, 100 - link_count)
        expected_lines = []
        for index, chapter in enumerate(chapters):
            expected_lines.append(chapter)
            if index < link_count:
                expected_lines.append(links[index])
        self.assertEqual(lines, expected_lines)
        self.assertGreater(len(f"{description}\n{links[link_count]}".encode("utf-8")), 5000)

    def test_video_body_reports_only_omitted_links_when_all_chapters_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "releases.csv"
            self._write_weekly_tracklist(csv_path)
            body, info = youtube_upload.build_video_body(
                title="Weekly releases",
                description="Weekly releases.",
                tracklist_csv=csv_path,
                chart_name="kpop_new_week",
            )

        self.assertEqual(info["truncated_chapters"], 0)
        self.assertEqual(info["chapter_count"], 100)
        description = body["snippet"]["description"]
        omitted_links = 100 - description.count("\nhttps://youtu.be/")
        self.assertGreater(omitted_links, 0)
        self.assertEqual(info["notices"], [
            f"Notice: left out video links for {omitted_links} song(s) to stay within 5000 UTF-8 bytes.",
        ])

    def test_linked_description_keeps_only_whole_chapters_when_chapters_overflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "releases.csv"
            csv_path.write_text(
                "rank,title,artist,url\n" + "".join(
                    f"{rank},노래 S{rank},Artist,https://youtu.be/abcdefgh{rank:03d}\n"
                    for rank in range(1, 121)
                ),
                encoding="utf-8",
            )
            first_chapter = "0:00 120. Artist - 노래 S120"
            second_chapter = "0:14 119. Artist - 노래 S119"
            boundary = f"\n\n{first_chapter}\n{second_chapter}"
            base = "a" * (5000 - len(boundary.encode("utf-8")))
            body, info = youtube_upload.build_video_body(
                title="New releases",
                description=base,
                tracklist_csv=csv_path,
                chart_name="kpop_newest",
            )

        prefix, _, tracklist = body["snippet"]["description"].partition("\n\n")
        self.assertEqual(prefix, base)
        self.assertEqual(tracklist.splitlines(), [first_chapter, second_chapter])
        self.assertEqual(info["chapter_count"], 2)
        self.assertEqual(info["truncated_chapters"], 118)
        self.assertEqual(info["notices"], [
            "Notice: truncated 118 tracklist chapter(s) to stay within 5000 UTF-8 bytes.",
            "Notice: left out video links for 120 song(s) to stay within 5000 UTF-8 bytes.",
        ])

    def test_act_chart_chapters_and_description_uppercase_act_names_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            act_csv = root / "kpop_4th_gen_girl_group_acts_top20.csv"
            act_csv.write_text(
                "rank,title,artist,url,start,end,act,releases,debut_year\n"
                "1,Supernova,aespa,https://youtu.be/actvid00001,60,75,aespa,42,2020\n"
                "2,Wannabe,Itzy,https://youtu.be/actvid00002,60,75,Itzy,38,2019\n"
                "3,Antifragile,Le Sserafim,https://youtu.be/actvid00003,60,75,Le Sserafim,28,2022\n"
                "4,La Vie en Rose,Iz*One,https://youtu.be/actvid00004,60,75,Iz*One,24,2018\n"
                "5,,Ateez <Live>,https://youtu.be/actvid00005,60,75,Ateez <Live>,20,2018\n",
                encoding="utf-8",
            )
            expected_chapters = [
                "0:00 5. ATEEZ (LIVE)",
                "0:14 4. IZ*ONE - La Vie en Rose",
                "0:28 3. LE SSERAFIM - Antifragile",
                "0:43 2. ITZY - Wannabe",
                "0:57 1. AESPA - Supernova",
            ]
            self.assertEqual(
                youtube_upload.build_tracklist_lines(act_csv, charts_dir=root),
                [(line, None) for line in expected_chapters],
            )
            body, info = youtube_upload.build_video_body(
                title="Top 20 4th Gen Girl Groups",
                description="All-time 4th gen girl groups.",
                tracklist_csv=act_csv,
                chart_name="kpop_4th_gen_girl_group_acts_top20",
            )
            self.assertEqual(info["chapter_count"], 5)
            self.assertEqual(
                body["snippet"]["description"].splitlines(),
                [
                    "All-time 4th gen girl groups.",
                    "",
                    *expected_chapters,
                ],
            )


class ResumableUploadAndRetryTest(unittest.TestCase):
    def setUp(self):
        _FakeMediaFileUpload.instances.clear()

    def _make_video(self, directory: Path) -> Path:
        video = directory / "sample.mp4"
        video.write_bytes(b"0" * 1024)
        return video

    def test_dry_run_requires_no_credentials_no_network_and_creates_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg_dir = base / "empty_cfg"
            cfg_dir.mkdir()
            video = self._make_video(base)
            (base / "render_meta.json").write_text(
                '{"intro_duration": 0.0, "song_starts": {"2": 0.0, "1": 14.0}}', encoding="utf-8",
            )
            csv_path = base / "tracklist.csv"
            csv_path.write_text(
                "rank,title,artist,start,end\n"
                "1,Song One,Artist A,10,25\n"
                "2,Song Two,Artist B,20,35\n",
                encoding="utf-8",
            )
            fixed_now = datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)

            with mock.patch.dict(os.environ, {"SONGRANKING_CONFIG_DIR": str(cfg_dir)}, clear=False), \
                 mock.patch.object(youtube_upload, "get_authenticated_service") as auth_mock, \
                 mock.patch.object(api_budget, "record_youtube_units") as budget_mock:
                result = youtube_upload.upload_video(
                    video,
                    title="My Chart Video",
                    description="Intro line.",
                    tracklist_csv=csv_path,
                    tags=["kpop, chart", "Chart"],
                    privacy="public",
                    publish_at="2026-12-06T12:00:00Z",
                    dry_run=True,
                    now=fixed_now,
                )

            auth_mock.assert_not_called()
            budget_mock.assert_not_called()
            self.assertEqual(list(cfg_dir.iterdir()), [])
            self.assertTrue(result["dry_run"])
            self.assertEqual(result["video_bytes"], 1024)
            self.assertEqual(result["chapter_count"], 2)
            self.assertEqual(result["truncated_chapters"], 0)
            self.assertEqual(result["body"]["status"]["privacyStatus"], "private")
            self.assertEqual(result["body"]["status"]["publishAt"], "2026-12-06T12:00:00Z")
            self.assertEqual(result["body"]["status"]["selfDeclaredMadeForKids"], False)
            self.assertEqual(result["body"]["snippet"]["tags"], ["kpop", "chart"])
            self.assertEqual(len(result["notices"]), 1)

    def test_upload_succeeds_across_chunks_closes_stream_and_never_touches_api_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = self._make_video(Path(tmp))
            request = mock.MagicMock()
            request.next_chunk.side_effect = [
                (_FakeStatus(0.5), None),
                (_FakeStatus(1.0), {"id": "abc123XYZ"}),
            ]
            service = mock.MagicMock()
            service.videos.return_value.insert.return_value = request

            stdout = io.StringIO()
            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 mock.patch.object(shutdown, "requested", return_value=False), \
                 mock.patch.object(api_budget, "record_youtube_units") as budget_mock, \
                 contextlib.redirect_stdout(stdout):
                result = youtube_upload.upload_video(
                    video,
                    title="Live Upload Test",
                    youtube_service=service,
                )

            self.assertFalse(result["dry_run"])
            self.assertEqual(result["video_id"], "abc123XYZ")
            self.assertEqual(result["url"], "https://youtu.be/abc123XYZ")
            self.assertEqual(len(_FakeMediaFileUpload.instances), 1)
            self.assertEqual(_FakeMediaFileUpload.instances[0].chunksize, youtube_upload.CHUNK_SIZE)
            self.assertTrue(_FakeMediaFileUpload.instances[0].stream().closed)
            budget_mock.assert_not_called()
            self.assertIn("[upload] 50%", stdout.getvalue())
            self.assertIn("https://youtu.be/abc123XYZ", stdout.getvalue())

    def test_retries_transient_5xx_and_transport_errors_up_to_exact_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = self._make_video(Path(tmp))
            request = mock.MagicMock()
            request.next_chunk.side_effect = [
                _make_http_error(503),
                OSError("connection reset"),
                TimeoutError("timed out"),
                http.client.HTTPException("incomplete read"),
                _make_http_error(500),
                _make_http_error(502),
            ]
            service = mock.MagicMock()
            service.videos.return_value.insert.return_value = request
            sleeps = []

            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 mock.patch.object(shutdown, "requested", return_value=False):
                with self.assertRaises(Exception) as ctx:
                    youtube_upload.upload_video(
                        video,
                        title="Retry Cap Test",
                        youtube_service=service,
                        sleep_fn=sleeps.append,
                    )

            self.assertEqual(getattr(ctx.exception.resp, "status", None), 502)
            self.assertEqual(request.next_chunk.call_count, youtube_upload.MAX_CHUNK_RETRIES + 1)
            self.assertEqual(sleeps, [2, 4, 8, 16, 32])
            self.assertTrue(_FakeMediaFileUpload.instances[-1].stream().closed)

    def test_dns_error_retries_up_to_exact_cap(self):
        from httplib2 import ServerNotFoundError

        with tempfile.TemporaryDirectory() as tmp:
            service = mock.MagicMock()
            request = service.videos.return_value.insert.return_value
            request.next_chunk.side_effect = ServerNotFoundError("Cannot resolve host")
            sleeps = []
            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 mock.patch.object(shutdown, "requested", return_value=False), \
                 self.assertRaises(ServerNotFoundError):
                youtube_upload.upload_video(
                    self._make_video(Path(tmp)), title="DNS retry",
                    youtube_service=service, sleep_fn=sleeps.append,
                )

            self.assertEqual(request.next_chunk.call_count, youtube_upload.MAX_CHUNK_RETRIES + 1)
            self.assertEqual(sleeps, [2, 4, 8, 16, 32])
            self.assertTrue(_FakeMediaFileUpload.instances[-1].stream().closed)

    def test_retries_recover_and_reset_retry_counter_after_chunk_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = self._make_video(Path(tmp))
            request = mock.MagicMock()
            request.next_chunk.side_effect = [
                _make_http_error(504),
                (_FakeStatus(0.5), None),
                OSError("brief blip"),
                (_FakeStatus(1.0), {"id": "recovered99"}),
            ]
            service = mock.MagicMock()
            service.videos.return_value.insert.return_value = request
            sleeps = []

            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 mock.patch.object(shutdown, "requested", return_value=False), \
                 contextlib.redirect_stdout(io.StringIO()):
                result = youtube_upload.upload_video(
                    video,
                    title="Recovery Test",
                    youtube_service=service,
                    sleep_fn=sleeps.append,
                )

            self.assertEqual(result["video_id"], "recovered99")
            self.assertEqual(sleeps, [2, 2])
            self.assertTrue(_FakeMediaFileUpload.instances[-1].stream().closed)

    def test_non_5xx_http_error_fails_immediately_without_retries(self):
        for status_code in (400, 401, 403, 404):
            with tempfile.TemporaryDirectory() as tmp:
                video = self._make_video(Path(tmp))
                request = mock.MagicMock()
                request.next_chunk.side_effect = _make_http_error(status_code)
                service = mock.MagicMock()
                service.videos.return_value.insert.return_value = request
                sleeps = []

                with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                     mock.patch.object(shutdown, "requested", return_value=False):
                    with self.assertRaises(Exception) as ctx:
                        youtube_upload.upload_video(
                            video,
                            title=f"Error {status_code}",
                            youtube_service=service,
                            sleep_fn=sleeps.append,
                        )

                self.assertEqual(ctx.exception.resp.status, status_code)
                self.assertEqual(request.next_chunk.call_count, 1)
                self.assertEqual(sleeps, [])
                self.assertTrue(_FakeMediaFileUpload.instances[-1].stream().closed)

    def test_shutdown_cancellation_before_start_between_chunks_and_before_sleep(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = self._make_video(Path(tmp))

            # 1. Cancelled before start.
            service = mock.MagicMock()
            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 mock.patch.object(shutdown, "requested", return_value=True):
                with self.assertRaises(KeyboardInterrupt):
                    youtube_upload.upload_video(video, title="Cancel Start", youtube_service=service)
            service.videos.assert_not_called()

            # 2. Cancelled between chunks.
            request = mock.MagicMock()
            request.next_chunk.return_value = (_FakeStatus(0.5), None)
            service = mock.MagicMock()
            service.videos.return_value.insert.return_value = request
            # False before start, False before chunk 1, True before chunk 2.
            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 mock.patch.object(shutdown, "requested", side_effect=[False, False, True]), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt):
                    youtube_upload.upload_video(video, title="Cancel Mid", youtube_service=service)
            self.assertEqual(request.next_chunk.call_count, 1)
            self.assertTrue(_FakeMediaFileUpload.instances[-1].stream().closed)

            # 3. Cancelled before retry sleep.
            request = mock.MagicMock()
            request.next_chunk.side_effect = _make_http_error(503)
            service = mock.MagicMock()
            service.videos.return_value.insert.return_value = request
            sleeps = []
            # False before start, False before chunk 1, True before sleep.
            with mock.patch("googleapiclient.http.MediaFileUpload", _FakeMediaFileUpload), \
                 mock.patch.object(shutdown, "requested", side_effect=[False, False, True]):
                with self.assertRaises(KeyboardInterrupt):
                    youtube_upload.upload_video(
                        video, title="Cancel Sleep", youtube_service=service, sleep_fn=sleeps.append,
                    )
            self.assertEqual(sleeps, [])
            self.assertTrue(_FakeMediaFileUpload.instances[-1].stream().closed)

    def test_description_and_description_file_conflict_and_bom_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            video = self._make_video(base)
            desc_file = base / "desc.txt"
            desc_file.write_bytes(b"\xef\xbb\xbfLoaded from file.\r\nSecond line.")

            with self.assertRaises(ValueError):
                youtube_upload.upload_video(
                    video,
                    title="Conflict",
                    description="Inline",
                    description_file=desc_file,
                    dry_run=True,
                )

            result = youtube_upload.upload_video(
                video,
                title="From File",
                description_file=desc_file,
                dry_run=True,
            )
            self.assertEqual(result["body"]["snippet"]["description"], "Loaded from file.\nSecond line.")


class RunCliUploadTest(unittest.TestCase):
    def test_command_options_are_scoped_to_their_command(self):
        workers = ["--limit", "4", "--download-workers", "2", "--encode-workers", "3"]
        cases = [
            ("csv", ["--file", "chart.csv", "--offline", *workers], ["--q", "kpop"], "run.run_pipeline"),
            ("search", ["--q", "kpop", "--no-filter", *workers], ["--offline"], "run.run_pipeline"),
            ("clean", [], ["--limit", "4"], "run.run_pipeline"),
            ("sync", ["--genre", "kpop", "--genre", "jpop", "--no-ai", "--skip-audit",
                      "--published-after", "2026-11-15"], ["--offline"], "registry.db.pull_to_local"),
            ("chart", ["--name", "kpop_alltime", "--debut", *workers], ["--offline"], "run.run_pipeline"),
            ("decouple", ["--genre", "kpop", "--yes"], ["--prompt", "test"], "registry.decouple.decouple"),
            ("regroup", ["--genre", "kpop", "--ai"], ["--yes"], "registry.regroup.regroup_all"),
            ("merge-versions", ["--genre", "kpop", "--yes"], ["--no-ai"], "registry.merge_versions.merge_versions"),
            ("clean-db", ["--yes"], ["--genre", "kpop"], "registry.db_hygiene.clean_db"),
            ("audit", ["--prompt", "test"], ["--yes"], "registry.grouping_audit.run_manual_audit"),
            ("pull", [], ["--offline"], "registry.db.pull_to_local"),
            ("push", [], ["--offline"], "registry.db.push_from_local"),
            ("upload", ["out.mp4", "--title", "Test", "--description", "Text", "--dry-run",
                        "--tracklist-csv", "chart.csv", "--chart-name", "kpop_alltime",
                        "--tags", "kpop", "--tags", "new", "--category-id", "10",
                        "--privacy", "private", "--publish-at", "2100-01-01T00:00:00Z",
                        "--client-secret", "credentials.json"],
             ["--offline"], "shared.youtube_upload.upload_video"),
        ]

        class Dispatched(Exception):
            pass

        for command, options, foreign, handler in cases:
            with self.subTest(command=command), ExitStack() as stack:
                stack.enter_context(mock.patch.object(config, "load_env"))
                stack.enter_context(mock.patch.object(config, "configure_console"))
                version_check = stack.enter_context(mock.patch.object(run, "ensure_yt_dlp_up_to_date"))
                dispatch = stack.enter_context(mock.patch(handler, side_effect=Dispatched))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                stderr = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

                with mock.patch("sys.argv", ["run.py", command, *options]), self.assertRaises(Dispatched):
                    run.main()
                dispatch.assert_called_once()
                if command == "upload":
                    self.assertEqual(dispatch.call_args.kwargs["client_secret_path"], Path("credentials.json"))
                if command == "chart":
                    self.assertTrue(dispatch.call_args.kwargs["debut"])
                dispatch.reset_mock()
                version_check.reset_mock()

                with mock.patch("sys.argv", ["run.py", command, *options, *foreign]):
                    with self.assertRaises(SystemExit) as result:
                        run.main()
                self.assertEqual(result.exception.code, 2)
                self.assertIn(f"unrecognized arguments: {foreign[0]}", stderr.getvalue())
                dispatch.assert_not_called()
                version_check.assert_not_called()

    def test_regroup_rejects_conflicting_grouping_options(self):
        with mock.patch("sys.argv", ["run.py", "regroup", "--ai", "--no-ai"]), \
             mock.patch.object(config, "load_env"), \
             mock.patch.object(config, "configure_console"), \
             mock.patch("registry.regroup.regroup_all") as regroup, \
             contextlib.redirect_stderr(io.StringIO()), \
             contextlib.redirect_stdout(io.StringIO()), \
             self.assertRaises(SystemExit) as result:
            run.main()
        self.assertEqual(result.exception.code, 2)
        regroup.assert_not_called()

    def test_cli_upload_dry_run_skips_ytdlp_check_and_outputs_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg_dir = base / "cfg"
            cfg_dir.mkdir()
            video = base / "out.mp4"
            video.write_bytes(b"mp4bytes")

            stdout = io.StringIO()
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"SONGRANKING_CONFIG_DIR": str(cfg_dir)}, clear=False), \
                 mock.patch("sys.argv", [
                     "run.py", "upload", str(video),
                     "--title", "CLI Dry Run",
                     "--tags", "kpop, weekly",
                     "--tags", "charts",
                     "--privacy", "unlisted",
                     "--publish-at", "2099-01-01T00:00:00Z",
                     "--dry-run",
                 ]), \
                 mock.patch.object(run.config, "load_env"), \
                 mock.patch.object(run.config, "configure_console"), \
                 mock.patch.object(run, "ensure_yt_dlp_up_to_date") as ytdlp_check, \
                 contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                run.main()

            ytdlp_check.assert_not_called()
            payload = json.loads(stdout.getvalue())
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["body"]["snippet"]["title"], "CLI Dry Run")
            self.assertEqual(payload["body"]["snippet"]["tags"], ["kpop", "weekly", "charts"])
            self.assertEqual(payload["body"]["status"]["privacyStatus"], "private")
            self.assertIn("private", stderr.getvalue())
            self.assertEqual(list(cfg_dir.iterdir()), [])

    def test_cli_upload_rejects_missing_args_and_conflicting_description_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            video = base / "out.mp4"
            video.write_bytes(b"mp4bytes")
            desc_file = base / "desc.txt"
            desc_file.write_text("file text", encoding="utf-8")

            cases = [
                (["run.py", "upload", "--title", "No Video"], "required: MP4", 2),
                (["run.py", "upload", str(video)], "Video title must not be empty", 1),
                ([
                    "run.py", "upload", str(video), "--title", "Both",
                    "--description", "inline", "--description-file", str(desc_file),
                ], "not allowed with argument", 2),
            ]
            for argv, expected, expected_exit in cases:
                stderr = io.StringIO()
                with mock.patch("sys.argv", argv), \
                     mock.patch.object(run.config, "load_env"), \
                     mock.patch.object(run.config, "configure_console"), \
                     mock.patch.object(run, "ensure_yt_dlp_up_to_date") as ytdlp_check, \
                     contextlib.redirect_stderr(stderr), \
                     self.assertRaises(SystemExit) as ctx:
                    run.main()
                self.assertEqual(ctx.exception.code, expected_exit)
                self.assertIn(expected, stderr.getvalue())
                ytdlp_check.assert_not_called()

    def test_cli_upload_missing_video_exits_with_code_1(self):
        stderr = io.StringIO()
        with mock.patch("sys.argv", [
            "run.py", "upload", "/nonexistent/path/video.mp4", "--title", "Missing", "--dry-run",
        ]), \
             mock.patch.object(run.config, "load_env"), \
             mock.patch.object(run.config, "configure_console"), \
             contextlib.redirect_stderr(stderr), \
             self.assertRaises(SystemExit) as ctx:
            run.main()
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("Error:", stderr.getvalue())

    def test_cli_non_upload_commands_reject_extra_positional_argument(self):
        for cmd, options in (("chart", ["--name", "kpop_alltime"]), ("sync", []), ("csv", []), ("push", [])):
            stderr = io.StringIO()
            with mock.patch("sys.argv", ["run.py", cmd, *options, "unexpected.mp4"]), \
                 mock.patch.object(run.config, "load_env"), \
                 mock.patch.object(run.config, "configure_console"), \
                 contextlib.redirect_stderr(stderr), \
                 self.assertRaises(SystemExit) as ctx:
                run.main()
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("unrecognized arguments: unexpected.mp4", stderr.getvalue())

    def test_cli_rejects_upload_flags_on_non_upload_commands(self):
        from registry import db

        cases = [
            (["run.py", "push", "--dry-run"], "--dry-run"),
            (["run.py", "chart", "--name", "kpop_alltime", "--privacy", "private"], "--privacy"),
            (["run.py", "sync", "--category-id", "10"], "--category-id"),
            (["run.py", "csv", "--title", "Wrong Mode"], "--title"),
        ]
        for argv, expected_flag in cases:
            stderr = io.StringIO()
            with mock.patch("sys.argv", argv), \
                 mock.patch.object(run.config, "load_env"), \
                 mock.patch.object(run.config, "configure_console"), \
                 mock.patch.object(db, "push_from_local") as push_mock, \
                 mock.patch.object(run, "run_pipeline") as pipeline_mock, \
                 contextlib.redirect_stderr(stderr), \
                 self.assertRaises(SystemExit) as ctx:
                run.main()
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn(expected_flag, stderr.getvalue())
            push_mock.assert_not_called()
            pipeline_mock.assert_not_called()

    def test_cli_rejects_non_upload_flags_on_upload_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "out.mp4"
            video.write_bytes(b"mp4bytes")

            cases = [
                (["run.py", "upload", str(video), "--title", "T", "--offline"], "--offline"),
                (["run.py", "upload", str(video), "--title", "T", "--yes"], "--yes"),
                (["run.py", "upload", str(video), "--title", "T", "--q", "kpop"], "--q"),
                (["run.py", "upload", str(video), "--title", "T", "--download-workers", "4"], "--download-workers"),
                (["run.py", "upload", str(video), "--title", "T", "--encode-workers", "2"], "--encode-workers"),
                (["run.py", "upload", str(video), "--title", "T", "--name", "kpop_alltime"], "--name"),
            ]
            for argv, expected_flag in cases:
                stderr = io.StringIO()
                with mock.patch("sys.argv", argv), \
                     mock.patch.object(run.config, "load_env"), \
                     mock.patch.object(run.config, "configure_console"), \
                     mock.patch.object(youtube_upload, "upload_video") as upload_mock, \
                     contextlib.redirect_stderr(stderr), \
                     self.assertRaises(SystemExit) as ctx:
                    run.main()
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn(expected_flag, stderr.getvalue())
                upload_mock.assert_not_called()


class UnrankedReleaseDescriptionRulesTest(unittest.TestCase):
    EXPECTED_WEEKLY_BLURB = (
        "The list covers official K-pop music videos and live clips "
        "released in the last 7 days. Tracks come from artist, label, and distributor "
        "channels. The video plays up to 100 tracks from oldest to newest."
    )
    EXPECTED_DAILY_DATED_BLURB = (
        "The list covers official K-pop music videos and live clips "
        "released on Dec 6, 2026. Tracks come from artist, label, and distributor "
        "channels. The video plays up to 6 tracks from highest to lowest total YouTube views."
    )
    EXPECTED_DAILY_UNDATED_BLURB = (
        "The list covers official K-pop music videos and live clips "
        "released on that day. Tracks come from artist, label, and distributor "
        "channels. The video plays up to 6 tracks from highest to lowest total YouTube views."
    )

    def test_weekly_new_releases_description_includes_rules_blurb(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "kpop_new_week.csv"
            csv_path.write_text(
                "rank,title,artist,url\n"
                "1,Latest Track,Artist A,https://www.youtube.com/watch?v=abcdefghij1\n"
                "2,Earlier Track,Artist B,https://www.youtube.com/watch?v=abcdefghij2\n",
                encoding="utf-8",
            )
            self.assertEqual(
                youtube_upload.default_chart_description_intro("kpop_new_week"),
                self.EXPECTED_WEEKLY_BLURB,
            )
            body, info = youtube_upload.build_video_body(
                title="New K-Pop Releases This Week",
                tracklist_csv=csv_path,
                chart_name="kpop_new_week",
            )
            desc = body["snippet"]["description"]
            opener, _, rest = desc.partition("\n\n")
            self.assertTrue(opener.startswith("New releases from #ArtistA and #ArtistB. These #KPop songs came out from "))
            self.assertTrue(rest.startswith(self.EXPECTED_WEEKLY_BLURB + "\n\n"))
            tracklist = rest.split("\n\n", 1)[1].splitlines()
            self.assertEqual(tracklist, [
                "0:00 Artist B - Earlier Track",
                "https://youtu.be/abcdefghij2",
                "0:14 Artist A - Latest Track",
                "https://youtu.be/abcdefghij1",
            ])
            self.assertEqual(info["chapter_count"], 2)

            custom_body, _ = youtube_upload.build_video_body(
                title="New K-Pop Releases This Week",
                description="Custom weekly note.",
                tracklist_csv=csv_path,
                chart_name="kpop_new_week",
            )
            self.assertTrue(custom_body["snippet"]["description"].startswith("Custom weekly note.\n\n"))

    def test_daily_new_releases_description_includes_rules_blurb_with_tracks(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "kpop_released_today.csv"
            csv_path.write_text(
                "rank,title,artist,url\n"
                "1,Top Release,Artist A,https://www.youtube.com/watch?v=abcdefghij1\n"
                "2,Second Release,Artist B,https://www.youtube.com/watch?v=abcdefghij2\n",
                encoding="utf-8",
            )
            self.assertEqual(
                youtube_upload.default_chart_description_intro("kpop_released_today"),
                self.EXPECTED_DAILY_UNDATED_BLURB,
            )
            self.assertEqual(
                youtube_upload.default_chart_description_intro(
                    "kpop_released_today", target_date="2026-12-06",
                ),
                self.EXPECTED_DAILY_DATED_BLURB,
            )
            body, info = youtube_upload.build_video_body(
                title="New K-Pop Releases (Dec 6, 2026) #Shorts",
                tracklist_csv=csv_path,
                chart_name="kpop_released_today",
                target_date="2026-12-06",
            )
            desc = body["snippet"]["description"]
            opener, _, rest = desc.partition("\n\n")
            self.assertEqual(
                opener, "New releases from #ArtistA and #ArtistB. These #KPop songs came out on December 6, 2026.",
            )
            self.assertTrue(rest.startswith(self.EXPECTED_DAILY_DATED_BLURB + "\n\n"))
            tracklist = rest.split("\n\n", 1)[1].splitlines()
            self.assertEqual(tracklist, [
                "0:00 Artist A - Top Release",
                "https://youtu.be/abcdefghij1",
                "0:08 Artist B - Second Release",
                "https://youtu.be/abcdefghij2",
            ])
            self.assertEqual(info["chapter_count"], 2)

    def test_daily_zero_release_csv_is_rejected_for_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "kpop_released_today.csv"
            csv_path.write_text("rank,title,artist,url\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no active ranked rows"):
                youtube_upload.build_video_body(
                    tracklist_csv=csv_path,
                    chart_name="kpop_released_today",
                    target_date="2026-12-06",
                )

    def test_rules_blurb_changes_with_chart_definition(self):
        base = {
            "genre": "kpop",
            "metric": "newest",
            "published_within_days": 7,
            "ranked": False,
            "required_video_kinds": ["mv", "live_clip"],
            "limit": 100,
        }
        base_blurb = youtube_upload.default_chart_description_intro("custom", base)
        self.assertEqual(base_blurb, self.EXPECTED_WEEKLY_BLURB)

        longer_window = youtube_upload.default_chart_description_intro(
            "custom", {**base, "published_within_days": 14},
        )
        self.assertIn("last 14 days", longer_window)
        self.assertNotIn("last 7 days", longer_window)

        one_day = youtube_upload.default_chart_description_intro(
            "custom", {**base, "published_within_days": 1},
        )
        self.assertIn("last 1 day.", one_day)

        dated = youtube_upload.default_chart_description_intro(
            "custom",
            {**base, "published_within_days": None, "target_date_only": True},
            target_date=date(2026, 12, 5),
        )
        self.assertIn("released on Dec 5, 2026.", dated)

        smaller_cap = youtube_upload.default_chart_description_intro(
            "custom", {**base, "limit": 12},
        )
        self.assertIn("up to 12 tracks", smaller_cap)
        self.assertNotIn("up to 100 tracks", smaller_cap)

        single_cap = youtube_upload.default_chart_description_intro(
            "custom", {**base, "limit": 1},
        )
        self.assertIn("up to 1 track ", single_cap)

        mv_only = youtube_upload.default_chart_description_intro(
            "custom", {**base, "required_video_kinds": ["mv"]},
        )
        self.assertIn("official K-pop music videos released", mv_only)
        self.assertNotIn("live clips", mv_only)

        three_kinds = youtube_upload.default_chart_description_intro(
            "custom",
            {**base, "required_video_kinds": ["mv", "performance", "lyric"]},
        )
        self.assertIn(
            "official K-pop music videos, performance videos, and lyric videos released",
            three_kinds,
        )

        no_kinds = youtube_upload.default_chart_description_intro(
            "custom", {**base, "required_video_kinds": None},
        )
        self.assertIn("official K-pop songs released", no_kinds)

        forward_newest = youtube_upload.default_chart_description_intro(
            "custom", {**base, "playback_order": "forward"},
        )
        self.assertIn("from newest to oldest.", forward_newest)

        reverse_views = youtube_upload.default_chart_description_intro(
            "custom", {**base, "metric": "cumulative", "playback_order": "reverse"},
        )
        self.assertIn("from lowest to highest total YouTube views.", reverse_views)

        gained_forward = youtube_upload.default_chart_description_intro(
            "custom",
            {**base, "metric": "gained", "window_days": 7, "playback_order": "forward"},
        )
        self.assertIn("from highest to lowest YouTube views gained in the last 7 days.", gained_forward)

        for invalid in (
            {**base, "required_video_kinds": ["mv", "bogus"]},
            {**base, "limit": 0},
            {**base, "published_within_days": 0},
            {**base, "target_date_only": True, "latest_release_date_only": True},
            {**base, "playback_order": "sideways"},
            {**base, "metric": "unknown"},
        ):
            with self.subTest(invalid=invalid):
                self.assertEqual(youtube_upload.default_chart_description_intro("custom", invalid), "")

    def test_worst_case_weekly_and_daily_descriptions_stay_under_5000_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            weekly_csv = Path(tmp) / "kpop_new_week.csv"
            weekly_csv.write_text(
                "rank,title,artist,url\n" + "".join(
                    f"{rank},아주 긴 신곡 제목 번호 {rank:03d} (Long Bilingual Title {rank:03d}),"
                    f"아티스트 그룹 이름 {rank:03d} (Artist Group {rank:03d}),"
                    f"https://www.youtube.com/watch?v=wkvid{rank:06d}\n"
                    for rank in range(1, 101)
                ),
                encoding="utf-8",
            )
            weekly_body, weekly_info = youtube_upload.build_video_body(
                title="New K-Pop Releases This Week",
                tracklist_csv=weekly_csv,
                chart_name="kpop_new_week",
            )
            weekly_desc = weekly_body["snippet"]["description"]
            weekly_opener, _, weekly_rest = weekly_desc.partition("\n\n")
            self.assertTrue(weekly_opener.startswith("New releases from #ArtistGroup001, #ArtistGroup002, "))
            # The opener may not cost chapters, so the blurb gives way when the chapters overflow.
            intro_only_kept = youtube_upload.compose_description(
                self.EXPECTED_WEEKLY_BLURB,
                youtube_upload.build_tracklist_lines(weekly_csv, chart_name="kpop_new_week"),
            )[1]
            self.assertGreaterEqual(weekly_info["chapter_count"], intro_only_kept)
            self.assertTrue(weekly_rest.startswith("0:00 "))
            self.assertLessEqual(len(weekly_desc.encode("utf-8")), 5000)
            self.assertLessEqual(weekly_info["description_bytes"], 5000)
            self.assertGreater(weekly_info["chapter_count"], 0)
            self.assertNotIn("\u2014", weekly_desc)

            daily_csv = Path(tmp) / "kpop_released_today.csv"
            daily_csv.write_text(
                "rank,title,artist,url\n" + "".join(
                    f"{rank},아주 긴 오늘의 신곡 제목 {rank} (Very Long Daily Release Title {rank}),"
                    f"아티스트 그룹 이름 {rank} (Artist Group {rank}),"
                    f"https://www.youtube.com/watch?v=dyvid{rank:06d}\n"
                    for rank in range(1, 7)
                ),
                encoding="utf-8",
            )
            daily_body, daily_info = youtube_upload.build_video_body(
                title="New K-Pop Releases (Dec 6, 2026) #Shorts",
                tracklist_csv=daily_csv,
                chart_name="kpop_released_today",
                target_date="2026-12-06",
            )
            daily_desc = daily_body["snippet"]["description"]
            self.assertTrue(daily_desc.partition("\n\n")[2].startswith(self.EXPECTED_DAILY_DATED_BLURB + "\n\n"))
            self.assertLessEqual(len(daily_desc.encode("utf-8")), 5000)
            self.assertLessEqual(daily_info["description_bytes"], 5000)
            self.assertEqual(daily_info["chapter_count"], 6)
            self.assertEqual(daily_desc.count("\nhttps://youtu.be/"), 6)
            self.assertEqual(daily_info["notices"], [])
            self.assertNotIn("\u2014", daily_desc)

    def test_ranked_description_intros_include_single_song_and_view_sources_rule_only_on_ranked_charts(self):
        ranked_charts = (
            "kpop_alltime",
            "jpop_alltime",
            "kpop_top_year",
            "kpop_weekly_gainers",
        )
        non_ranked_charts = (
            "kpop_new_week",
            "kpop_released_today",
            "kpop_newest",
            "jpop_newest",
            "kpop_songs_of_year",
            "kpop_girl_group_songs_of_year",
            "kpop_girl_group_acts_of_year",
        )

        for chart_name in ranked_charts:
            with self.subTest(ranked=chart_name):
                intro = youtube_upload.default_chart_description_intro(chart_name)
                self.assertIn("single-song official uploads", intro)
                self.assertIn("fan uploads", intro)
                self.assertIn("multi-song medleys", intro)
                self.assertIn("View Sources", intro)
                self.assertIn("under 1%", intro)
                self.assertNotIn("<", intro)
                self.assertNotIn(">", intro)
                self.assertNotIn("\u2014", intro)
                self.assertEqual(youtube_upload.validate_manual_description(intro), intro)

        for chart_name in non_ranked_charts:
            with self.subTest(non_ranked=chart_name):
                intro = youtube_upload.default_chart_description_intro(
                    chart_name,
                    target_date=date(2026, 12, 6),
                )
                self.assertNotIn("View Sources", intro)
                self.assertNotIn("single-song official uploads", intro)
                self.assertNotIn("multi-song medleys", intro)

    def test_longest_ranked_descriptions_with_rules_note_stay_under_5000_bytes(self):
        cases = (
            ("kpop_alltime", None, 200),
            ("kpop_top_year", "Top 100 K-Pop Songs of the Last Year", 100),
            ("kpop_weekly_gainers", "Top 50 Weekly K-Pop Gainers", 50),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for chart_name, title, count in cases:
                with self.subTest(chart_name=chart_name):
                    csv_path = Path(tmp) / f"{chart_name}.csv"
                    csv_path.write_text(
                        "rank,title,artist,url,start,end\n" + "".join(
                            f"{rank},아주 긴 랭킹 노래 제목 {rank:03d} (Very Long Ranked Song Title {rank:03d}),"
                            f"아티스트 그룹 이름 {rank:03d} (Artist Group {rank:03d}),"
                            f"https://www.youtube.com/watch?v=rkvid{rank:06d},60,75\n"
                            for rank in range(1, count + 1)
                        ),
                        encoding="utf-8",
                    )
                    body, info = youtube_upload.build_video_body(
                        title=title,
                        tracklist_csv=csv_path,
                        chart_name=chart_name,
                        target_date=date(2026, 12, 6),
                    )
                    desc = body["snippet"]["description"]
                    intro = youtube_upload.default_chart_description_intro(chart_name)
                    opener, _, rest = desc.partition("\n\n")
                    self.assertTrue(opener.startswith("Featuring #"))
                    if chart_name == "kpop_alltime":
                        as_of, _, rest = rest.partition("\n\n")
                        self.assertEqual(as_of, "Views as of Dec 6, 2026.")
                    self.assertTrue(rest.startswith(intro + "\n\n"))
                    self.assertLessEqual(len(desc.encode("utf-8")), 5000)
                    self.assertLessEqual(info["description_bytes"], 5000)
                    self.assertEqual(info["chapter_count"], count)
                    self.assertEqual(info["truncated_chapters"], 0)
                    self.assertEqual(youtube_upload.validate_manual_description(desc), desc)

    def test_ranked_shorts_append_comment_cta_without_affecting_long_form_or_daily_shorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            short_csv = Path(tmp) / "kpop_2022_top10_short-2022.csv"
            short_csv.write_text(
                "rank,title,artist,url,start,end\n"
                "1,Pink Venom,BLACKPINK,https://youtu.be/gQlMMD8auMs,60,64\n"
                "2,Shut Down,BLACKPINK,https://youtu.be/POe9SOEKotk,60,64\n",
                encoding="utf-8",
            )
            short_body, short_info = youtube_upload.build_video_body(
                title="Top 10 Most Viewed K-Pop Songs of 2022",
                tracklist_csv=short_csv,
                chart_name="kpop_2022_top10_short",
            )
            short_desc = short_body["snippet"]["description"]
            self.assertTrue(short_desc.endswith("\n\n" + youtube_upload.SHORTS_COMMENT_CTA))
            self.assertEqual(short_info["chapter_count"], 2)

            long_body, _ = youtube_upload.build_video_body(
                title="Top 100 K-Pop Songs of All Time (Dec 2026)",
                tracklist_csv=short_csv,
                chart_name="kpop_alltime",
                target_date=date(2026, 12, 20),
            )
            self.assertNotIn(youtube_upload.SHORTS_COMMENT_CTA, long_body["snippet"]["description"])

            daily_body, _ = youtube_upload.build_video_body(
                title="New K-Pop Releases (Dec 20, 2026) #Shorts",
                tracklist_csv=short_csv,
                chart_name="kpop_released_today",
                target_date="2026-12-20",
            )
            self.assertNotIn(youtube_upload.SHORTS_COMMENT_CTA, daily_body["snippet"]["description"])


if __name__ == "__main__":
    unittest.main()
