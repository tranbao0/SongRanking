import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import yaml

from .test_youtube_upload import _FakeMediaFileUpload, _make_http_error

import charts
import run
from shared import config, youtube_playlists, youtube_upload


class _Request:
    def __init__(self, fn):
        self._fn = fn

    def execute(self):
        return self._fn()


class _Resource:
    def __init__(self, client, name):
        self._client = client
        self._name = name

    def list(self, **params):
        return _Request(lambda: self._client.handle(self._name, "list", params))

    def insert(self, **params):
        return _Request(lambda: self._client.handle(self._name, "insert", params))


class FakeYouTube:
    """In-memory YouTube client: channel uploads, playlists, and playlist items, served in small pages."""

    def __init__(self, *, videos=(), playlists=None, playlist_privacy=None, page_size=2):
        self.page_size = page_size
        self.videos_by_id = {video["id"]: video for video in videos}
        self.upload_order = [video["id"] for video in videos]
        self.table = dict(playlists or {})
        self.privacy = {playlist_id: "public" for playlist_id in self.table}
        self.privacy.update(playlist_privacy or {})
        self.items = {playlist_id: [] for playlist_id in self.table}
        self.calls = []
        self.fail_inserts = None

    def channels(self):
        return _Resource(self, "channels")

    def playlists(self):
        return _Resource(self, "playlists")

    def playlistItems(self):
        return _Resource(self, "playlistItems")

    def videos(self):
        return _Resource(self, "videos")

    def writes(self):
        return [call for call in self.calls if call[1] == "insert"]

    def _page(self, entries, params):
        start = int(params.get("pageToken") or 0)
        page = entries[start:start + self.page_size]
        response = {"items": page}
        if start + self.page_size < len(entries):
            response["nextPageToken"] = str(start + self.page_size)
        return response

    def handle(self, resource, method, params):
        self.calls.append((resource, method, params))
        if method == "insert" and self.fail_inserts is not None:
            raise self.fail_inserts
        if resource == "channels":
            return {"items": [{"contentDetails": {"relatedPlaylists": {"uploads": "UU1"}}}]}
        if resource == "playlists" and method == "list":
            entries = [
                {"id": pid, "snippet": {"title": title}, "status": {"privacyStatus": self.privacy[pid]}}
                for pid, title in self.table.items() if params.get("id") in (None, pid)
            ]
            return self._page(entries, params)
        if resource == "playlists" and method == "insert":
            playlist_id = f"PL{len(self.table) + 1}"
            self.table[playlist_id] = params["body"]["snippet"]["title"]
            self.privacy[playlist_id] = params["body"]["status"]["privacyStatus"]
            self.items[playlist_id] = []
            return {"id": playlist_id}
        if resource == "playlistItems" and method == "list":
            if params["playlistId"] == "UU1":
                entries = [{"contentDetails": {"videoId": vid}} for vid in self.upload_order]
            else:
                entries = [
                    {"snippet": {"resourceId": {"kind": "youtube#video", "videoId": vid}}}
                    for vid in self.items[params["playlistId"]]
                ]
            return self._page(entries, params)
        if resource == "playlistItems" and method == "insert":
            snippet = params["body"]["snippet"]
            self.items[snippet["playlistId"]].append(snippet["resourceId"]["videoId"])
            return {"id": "item"}
        if resource == "videos":
            ids = params["id"].split(",")
            return {"items": [
                {
                    "id": vid,
                    "snippet": {"title": self.videos_by_id[vid]["title"], "publishedAt": "2026-12-09T08:00:00Z"},
                    "status": {"privacyStatus": self.videos_by_id[vid]["privacy"]},
                }
                for vid in ids if vid in self.videos_by_id
            ]}
        raise AssertionError(f"unexpected call {resource}.{method}")



class EnsurePlaylistTest(unittest.TestCase):
    def test_reuses_existing_title_case_insensitively_on_a_later_page(self):
        client = FakeYouTube(playlists={"PL1": "Other", "PL2": "Second", "PL3": "daily new k-pop releases"})
        playlist_id = youtube_playlists.ensure_playlist(client, "Daily New K-Pop Releases")
        self.assertEqual(playlist_id, "PL3")
        self.assertEqual(client.writes(), [])
        self.assertEqual(sum(1 for call in client.calls if call[0] == "playlists"), 2)

    def test_creates_playlist_once_then_reuses_it(self):
        client = FakeYouTube(playlists={"PL1": "Other"})
        with contextlib.redirect_stdout(io.StringIO()):
            first = youtube_playlists.ensure_playlist(client, "Top K-Pop Acts", description="Acts")
        second = youtube_playlists.ensure_playlist(client, "  top k-pop   acts ")
        self.assertEqual(first, second)
        inserts = client.writes()
        self.assertEqual(len(inserts), 1)
        self.assertEqual(inserts[0][2]["body"], {
            "snippet": {"title": "Top K-Pop Acts", "description": "Acts"},
            "status": {"privacyStatus": "public"},
        })

    def test_add_video_skips_a_duplicate_found_on_a_later_page(self):
        client = FakeYouTube(playlists={"PL1": "Shorts"})
        client.items["PL1"] = ["a", "b", "c"]
        self.assertFalse(youtube_playlists.add_video_to_playlist(client, "PL1", "c", video_privacy="public"))
        self.assertEqual(client.writes(), [])
        self.assertTrue(youtube_playlists.add_video_to_playlist(client, "PL1", "d", video_privacy="public"))
        self.assertFalse(youtube_playlists.add_video_to_playlist(client, "PL1", "d", video_privacy="public"))
        self.assertEqual(client.items["PL1"], ["a", "b", "c", "d"])
        self.assertEqual(len(client.writes()), 1)
        self.assertFalse(any(call[0] == "playlists" for call in client.calls))

    def test_add_video_refuses_a_non_public_video_in_a_public_playlist(self):
        for video_privacy in ("unlisted", "private", ""):
            for given in ("public", None, ""):
                with self.subTest(video_privacy=video_privacy, playlist_privacy=given):
                    client = FakeYouTube(playlists={"PL1": "Shorts"})
                    with self.assertRaises(youtube_playlists.NonPublicVideoError):
                        youtube_playlists.add_video_to_playlist(
                            client, "PL1", "v", video_privacy=video_privacy, playlist_privacy=given,
                        )
                    self.assertEqual(client.writes(), [])
                    self.assertEqual(client.items["PL1"], [])

    def test_add_video_allows_a_non_public_video_in_a_non_public_playlist(self):
        client = FakeYouTube(playlists={"PL1": "Drafts"}, playlist_privacy={"PL1": "unlisted"})
        self.assertTrue(youtube_playlists.add_video_to_playlist(client, "PL1", "v", video_privacy="unlisted"))
        self.assertEqual(client.items["PL1"], ["v"])

    def test_video_privacy_is_required(self):
        client = FakeYouTube(playlists={"PL1": "Shorts"})
        with self.assertRaises(TypeError):
            youtube_playlists.add_video_to_playlist(client, "PL1", "v")
        self.assertEqual(client.calls, [])


class ChartPlaylistTableTest(unittest.TestCase):
    def test_repository_charts_map_to_the_five_series_playlists(self):
        table = youtube_playlists.chart_playlists()
        entries = yaml.safe_load(config.CHARTS_FILE.read_text(encoding="utf-8"))
        for entry in entries:
            name = entry["name"]
            if entry.get("entity") == "act":
                self.assertEqual(table.get(name), "Top K-Pop Acts", name)
            elif name.startswith("kpop_4th_gen_") and not name.endswith("_top100"):
                self.assertEqual(table.get(name), "Top 10 K-Pop Shorts", name)
        self.assertEqual(table["kpop_released_today"], "Daily New K-Pop Releases")
        self.assertEqual(table["kpop_new_week"], "Weekly New K-Pop Releases")
        for name in ("kpop_alltime", "kpop_top_year", "kpop_songs_of_year",
                     "kpop_girl_group_songs_of_year", "kpop_weekly_gainers",
                     "kpop_boy_group_top100", "kpop_girl_group_top100", "kpop_3rd_gen_top100",
                     "kpop_4th_gen_top100"):
            self.assertEqual(table[name], "K-Pop Song Rankings", name)
        self.assertEqual(set(table.values()), {
            "Daily New K-Pop Releases", "Weekly New K-Pop Releases", "K-Pop Song Rankings",
            "Top 10 K-Pop Shorts", "Top K-Pop Acts",
        })
        for entry in entries:
            charts.load_definition(entry["name"])

    def test_title_rules_map_known_upload_titles(self):
        rules = youtube_playlists.title_rules()
        expected = {
            "New K-Pop Releases (Dec 10, 2026) #Shorts": ["Daily New K-Pop Releases"],
            "New K-Pop Releases This Week (Nov 27 - Dec 4, 2026)": ["Weekly New K-Pop Releases"],
            "The ACTUAL Top 200 Most Viewed K-Pop Songs of All Time (December 2026)": ["K-Pop Song Rankings"],
            "Top 10 Most Viewed 4th Gen K-Pop Girl Group Songs (Dec 2026) #Shorts": ["Top 10 K-Pop Shorts"],
            "Top 10 Most Viewed K-Pop Songs of 2026 (Dec 2026) #Shorts": ["Top 10 K-Pop Shorts"],
            "Top 15 Most Viewed K-Pop Girl Groups (One Song Each)": [],
            "Top 10 K-Pop Songs Where Non-MV Beat the MV #kpop #shorts": ["Top 10 K-Pop Shorts"],
            "Top 10 Most Viewed K-Pop Songs With No Official MV #kpop #shorts": ["Top 10 K-Pop Shorts"],
            "Top 10 Most Viewed K-Pop Songs of 2025": ["Top 10 K-Pop Shorts"],
            "Top 10 Most Viewed 4th Gen K-Pop Girl Group Songs (Dec 2026)": ["Top 10 K-Pop Shorts"],
            "Top 10 Most Viewed K-Pop Songs Every Year (2006-2026)": [],
            "Top 10 Most Viewed K-Pop Girl Group Acts of 2026": [],
            "Top 50 Most Viewed K-Pop Boy Group Songs of All Time": [],
            "Top 50 Most Viewed K-Pop Boy Group Songs of All Time (Dec 2026)": [],
            "Top 100 Most Viewed K-Pop Girl Group Songs of All Time (Dec 2026)": [],
            "Top 100 Most Viewed 4th Gen K-Pop Songs of All Time (Dec 2026)": [],
            "Top 15 Most Viewed K-Pop Songs From Each Girl Group (Dec 2026)": [],
            "Behind the scenes": [],
        }
        for title, playlists in expected.items():
            matched = sorted({playlist for _, pattern, playlist in rules if pattern.search(title)})
            self.assertEqual(matched, playlists, title)

    def test_loader_rejects_bad_playlist_fields(self):
        cases = [
            {"playlist": ""},
            {"upload_title_pattern": "^Top"},
            {"playlist": "Shorts", "upload_title_pattern": "("},
        ]
        for extra in cases:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "charts.yaml"
                entry = {"name": "x", "genre": "kpop", "metric": "cumulative", "window_days": None, "limit": 10}
                path.write_text(yaml.safe_dump([dict(entry, **extra)]), encoding="utf-8")
                with mock.patch.object(charts, "CHARTS_FILE", path), self.assertRaises(ValueError):
                    charts.load_definition("x")


class MissingScopeTest(unittest.TestCase):
    def _run(self, *, scopes, need_playlists, interactive):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        cfg = Path(tmp)
        self.enterContext(mock.patch.dict(os.environ, {"HOME": tmp, "SONGRANKING_CONFIG_DIR": str(cfg)}))
        secret = cfg / "client_secret.json"
        secret.write_text("{}", encoding="utf-8")
        token = cfg / "youtube_token.json"
        token.write_text(json.dumps({"token": "t", "refresh_token": "r", "scopes": scopes}), encoding="utf-8")
        legacy_creds = mock.MagicMock(valid=True, expired=False, refresh_token="r")
        new_creds = mock.MagicMock(valid=True)
        new_creds.to_json.return_value = json.dumps({"token": "n", "scopes": youtube_upload.SCOPES})
        flow = mock.MagicMock()
        flow.run_local_server.return_value = new_creds
        stack = self.enterContext(ExitStack())
        stack.enter_context(mock.patch("google.oauth2.credentials.Credentials.from_authorized_user_info",
                                       return_value=legacy_creds))
        flow_cls = stack.enter_context(mock.patch(
            "google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file", return_value=flow))
        build_fn = stack.enter_context(mock.patch("googleapiclient.discovery.build", return_value="svc"))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        def call():
            return youtube_upload.get_authenticated_service(
                client_secret_path=secret, token_path=token,
                need_playlists=need_playlists, interactive=interactive,
            )

        return call, token, flow_cls, build_fn, legacy_creds, new_creds

    def test_legacy_upload_token_raises_clear_error_when_not_interactive(self):
        call, token, flow_cls, build_fn, _, _ = self._run(
            scopes=[youtube_upload.UPLOAD_SCOPE], need_playlists=True, interactive=False,
        )
        with self.assertRaises(youtube_upload.MissingScopeError) as ctx:
            call()
        self.assertIn("run.py playlists", str(ctx.exception))
        self.assertIn("does not allow playlist changes", str(ctx.exception))
        self.assertTrue(token.is_file())
        self.assertIn(youtube_upload.UPLOAD_SCOPE, token.read_text(encoding="utf-8"))
        flow_cls.assert_not_called()
        build_fn.assert_not_called()

    def test_legacy_upload_token_signs_in_again_when_interactive(self):
        call, token, flow_cls, build_fn, _, new_creds = self._run(
            scopes=[youtube_upload.UPLOAD_SCOPE], need_playlists=True, interactive=True,
        )
        self.assertEqual(call(), "svc")
        flow_cls.assert_called_once()
        self.assertEqual(flow_cls.call_args.args[1], [youtube_upload.YOUTUBE_SCOPE])
        build_fn.assert_called_once_with("youtube", "v3", credentials=new_creds)
        self.assertIn(youtube_upload.YOUTUBE_SCOPE + '"', token.read_text(encoding="utf-8"))

    def test_legacy_upload_token_still_uploads_without_playlists(self):
        call, _, flow_cls, build_fn, legacy_creds, _ = self._run(
            scopes=[youtube_upload.UPLOAD_SCOPE], need_playlists=False, interactive=False,
        )
        self.assertEqual(call(), "svc")
        flow_cls.assert_not_called()
        build_fn.assert_called_once_with("youtube", "v3", credentials=legacy_creds)

    def test_full_scope_token_needs_no_new_sign_in(self):
        call, _, flow_cls, _, _, _ = self._run(
            scopes=[youtube_upload.YOUTUBE_SCOPE], need_playlists=True, interactive=False,
        )
        self.assertEqual(call(), "svc")
        flow_cls.assert_not_called()


class UploadAutoFilingTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.video = tmp / "short.mp4"
        self.video.write_bytes(b"\x00" * 64)
        self.enterContext(mock.patch.dict(sys.modules, {
            "googleapiclient.http": mock.MagicMock(MediaFileUpload=_FakeMediaFileUpload),
        }))
        self.privacy = "public"
        self.enterContext(mock.patch.object(youtube_upload, "build_video_body", side_effect=lambda **_: (
            {"snippet": {"title": "T"}, "status": {"privacyStatus": self.privacy}},
            {"notices": [], "description_bytes": 0, "chapter_count": 0, "truncated_chapters": 0},
        )))
        self.stdout = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def _service(self, **kwargs):
        client = FakeYouTube(**kwargs)
        insert = mock.MagicMock()
        insert.next_chunk.return_value = (None, {"id": "VID1"})
        videos = mock.MagicMock()
        videos.insert.return_value = insert
        client.videos = lambda: videos
        return client

    def _upload(self, service, **kwargs):
        return youtube_upload.upload_video(self.video, title="T", auto_thumbnail=False,
                                           youtube_service=service, **kwargs)

    def test_chart_playlist_from_charts_yaml(self):
        service = self._service(playlists={"PL9": "Daily New K-Pop Releases"})
        with mock.patch.object(youtube_upload, "_resolve_chart_entry",
                               return_value=("kpop_released_today", {})):
            result = self._upload(service, chart_name="kpop_released_today")
        self.assertEqual(result["playlist"], {"title": "Daily New K-Pop Releases", "id": "PL9",
                                              "added": True, "error": None})
        self.assertEqual(service.items["PL9"], ["VID1"])

    def test_non_public_upload_skips_filing_and_creates_no_playlist(self):
        for privacy in ("unlisted", "private"):
            with self.subTest(privacy=privacy):
                self.privacy = privacy
                self.stdout.truncate(0)
                self.stdout.seek(0)
                service = self._service()
                with mock.patch.object(youtube_upload, "_resolve_chart_entry",
                                       return_value=("kpop_released_today", {})):
                    result = self._upload(service, chart_name="kpop_released_today")
                self.assertEqual(result["video_id"], "VID1")
                self.assertIsNone(result["playlist"])
                self.assertEqual(service.calls, [])
                self.assertEqual(service.table, {})
                line = (f'The video is {privacy}, so SongRanking does not add it to the playlist '
                        '"Daily New K-Pop Releases". After you publish the video, '
                        'run "python run.py playlists --apply".')
                self.assertIn(line, result["notices"])
                self.assertEqual(self.stdout.getvalue().count(line), 1)
                self.assertEqual(self.stderr.getvalue(), "")

    def test_non_public_upload_does_not_ask_for_playlist_access(self):
        self.privacy = "unlisted"
        service = self._service()
        with mock.patch.object(youtube_upload, "get_authenticated_service", return_value=service) as auth:
            result = youtube_upload.upload_video(self.video, title="T", auto_thumbnail=False,
                                                 playlist="Top K-Pop Acts")
        self.assertFalse(auth.call_args.kwargs["need_playlists"])
        self.assertIsNone(result["playlist"])
        self.assertEqual(service.calls, [])

    def test_non_public_dry_run_shows_no_playlist(self):
        self.privacy = "unlisted"
        result = youtube_upload.upload_video(self.video, title="T", auto_thumbnail=False, dry_run=True,
                                             playlist="Top K-Pop Acts")
        self.assertIsNone(result["playlist"])
        self.assertTrue(any('"Top K-Pop Acts"' in notice for notice in result["notices"]))

    def test_playlist_option_overrides_chart_and_creates_playlist(self):
        service = self._service()
        result = self._upload(service, playlist="Top 10 K-Pop Shorts")
        self.assertEqual(result["playlist"]["title"], "Top 10 K-Pop Shorts")
        self.assertEqual(service.table, {"PL1": "Top 10 K-Pop Shorts"})
        self.assertEqual(service.items["PL1"], ["VID1"])

    def test_no_playlist_skips_filing(self):
        service = self._service()
        with mock.patch.object(youtube_upload, "_resolve_chart_entry",
                               return_value=("kpop_released_today", {})):
            result = self._upload(service, chart_name="kpop_released_today", file_in_playlist=False)
        self.assertIsNone(result["playlist"])
        self.assertEqual(service.calls, [])

    def test_playlist_error_keeps_the_successful_upload(self):
        service = self._service()
        service.fail_inserts = _make_http_error(403, "Forbidden")
        result = self._upload(service, playlist="Top K-Pop Acts")
        self.assertEqual(result["video_id"], "VID1")
        self.assertFalse(result["playlist"]["added"])
        self.assertIn("was not added to the playlist", result["playlist"]["error"])
        self.assertIn("https://youtu.be/VID1", result["playlist"]["error"])
        self.assertIn(result["playlist"]["error"], result["notices"])
        self.assertIn("was not added", self.stderr.getvalue())

    def test_legacy_token_uploads_and_warns_about_the_playlist(self):
        service = self._service()
        scope_error = youtube_upload.MissingScopeError("sign in again")
        with mock.patch.object(youtube_upload, "get_authenticated_service",
                               side_effect=[scope_error, service]) as auth:
            result = youtube_upload.upload_video(self.video, title="T", auto_thumbnail=False,
                                                 playlist="Top K-Pop Acts")
        self.assertEqual(result["video_id"], "VID1")
        self.assertTrue(auth.call_args_list[0].kwargs["need_playlists"])
        self.assertFalse(auth.call_args_list[0].kwargs["interactive"])
        self.assertNotIn("need_playlists", auth.call_args_list[1].kwargs)
        self.assertIn("sign in again", result["playlist"]["error"])
        self.assertEqual(service.calls, [])

    def test_dry_run_shows_playlist(self):
        result = youtube_upload.upload_video(self.video, title="T", auto_thumbnail=False, dry_run=True,
                                             playlist="Top K-Pop Acts")
        self.assertEqual(result["playlist"], "Top K-Pop Acts")

    def test_cli_passes_playlist_options(self):
        for argv, playlist, file_in in (
            (["--playlist", "Top 10 K-Pop Shorts"], "Top 10 K-Pop Shorts", True),
            (["--no-playlist"], None, False),
            ([], None, True),
        ):
            with self.subTest(argv=argv), \
                 mock.patch.object(sys, "argv", ["run.py", "upload", str(self.video), *argv]), \
                 mock.patch.object(youtube_upload, "upload_video", return_value={}) as upload:
                run.main()
            self.assertEqual(upload.call_args.kwargs["playlist"], playlist)
            self.assertEqual(upload.call_args.kwargs["file_in_playlist"], file_in)


def _channel():
    return FakeYouTube(
        videos=[
            {"id": "d1", "title": "New K-Pop Releases (Dec 10, 2026) #Shorts", "privacy": "unlisted"},
            {"id": "a1", "title": "The ACTUAL Top 200 Most Viewed K-Pop Songs of All Time (December 2026)",
             "privacy": "public"},
            {"id": "s1", "title": "Top 10 K-Pop Songs Where Non-MV Beat the MV #kpop #shorts", "privacy": "unlisted"},
            {"id": "s2", "title": "Top 10 Most Viewed K-Pop Songs With No Official MV #kpop #shorts",
             "privacy": "public"},
            {"id": "p1", "title": "New K-Pop Releases (Dec 9, 2026) #Shorts", "privacy": "private"},
            {"id": "x1", "title": "Channel trailer", "privacy": "public"},
            {"id": "u1", "title": "Behind the scenes", "privacy": "unlisted"},
        ],
        playlists={"PL1": "K-Pop Song Rankings"},
    )


class OrganizerTest(unittest.TestCase):
    def test_plan_maps_uploads_and_makes_only_list_calls(self):
        client = _channel()
        client.items["PL1"] = ["a1"]
        plan = youtube_playlists.plan_organize(client)
        statuses = {row["video_id"]: (row["status"], row["playlist"]) for row in plan["rows"]}
        self.assertEqual(statuses, {
            "d1": ("skipped", "Daily New K-Pop Releases"),
            "a1": ("in_playlist", "K-Pop Song Rankings"),
            "s1": ("skipped", "Top 10 K-Pop Shorts"),
            "s2": ("add", "Top 10 K-Pop Shorts"),
            "p1": ("skipped", "Daily New K-Pop Releases"),
            "x1": ("unmatched", None),
            "u1": ("skipped", None),
        })
        reasons = {row["video_id"]: row["reason"] for row in plan["rows"] if row["status"] == "skipped"}
        self.assertEqual(reasons, {"d1": "video is unlisted", "s1": "video is unlisted",
                                   "p1": "video is private", "u1": "video is unlisted"})
        self.assertEqual(plan["missing_playlists"], ["Top 10 K-Pop Shorts"])
        self.assertEqual(client.writes(), [])
        self.assertEqual(plan["read_units"], len(client.calls))
        self.assertEqual(plan["apply_units"], 1 * 51 + 1 * 50)

    def test_ambiguous_title_is_reported_not_filed(self):
        client = FakeYouTube(videos=[{"id": "v", "title": "Top 10 X #shorts", "privacy": "public"}])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "charts.yaml"
            path.write_text(yaml.safe_dump([
                {"name": "a", "playlist": "One", "upload_title_pattern": "^Top"},
                {"name": "b", "playlist": "Two", "upload_title_pattern": "#shorts"},
            ]), encoding="utf-8")
            plan = youtube_playlists.plan_organize(client, charts_file=path)
        self.assertEqual(plan["rows"][0]["status"], "ambiguous")
        self.assertIsNone(plan["rows"][0]["playlist"])

    def test_apply_creates_missing_playlists_and_is_idempotent(self):
        client = _channel()
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = youtube_playlists.apply_organize(client, youtube_playlists.plan_organize(client))
        self.assertEqual(outcome["errors"], [])
        self.assertEqual(outcome["created"], ["Top 10 K-Pop Shorts"])
        self.assertEqual(sorted(outcome["added"]), ["a1", "s2"])
        self.assertEqual(sorted(client.table.values()), ["K-Pop Song Rankings", "Top 10 K-Pop Shorts"])
        self.assertEqual(client.items, {"PL1": ["a1"], "PL2": ["s2"]})
        writes = len(client.writes())
        second = youtube_playlists.apply_organize(client, youtube_playlists.plan_organize(client))
        self.assertEqual(second, {"created": [], "added": [], "errors": []})
        self.assertEqual(len(client.writes()), writes)

    def _cli(self, *flags):
        client = _channel()
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["run.py", "playlists", *flags]), \
             mock.patch.object(youtube_upload, "get_authenticated_service", return_value=client) as auth, \
             contextlib.redirect_stdout(out):
            run.main()
        self.assertTrue(auth.call_args.kwargs["need_playlists"])
        return client, out.getvalue()

    def test_cli_dry_run_is_the_default_and_writes_nothing(self):
        for flags in ((), ("--dry-run",)):
            with self.subTest(flags=flags):
                client, out = self._cli(*flags)
                self.assertEqual(client.writes(), [])
                self.assertIn("UNMATCHED", out)
                self.assertIn("SKIPPED", out)
                self.assertIn("video is unlisted", out)
                self.assertIn("It skips 4 video(s) that are not public", out)
                self.assertIn("New playlist: Top 10 K-Pop Shorts", out)
                self.assertNotIn("New playlist: Daily New K-Pop Releases", out)
                self.assertIn("--apply uses about 151 more unit(s)", out)
                self.assertIn("--apply uses about", out)
                self.assertIn("No changes made", out)

    def test_cli_apply_writes(self):
        client, out = self._cli("--apply")
        self.assertEqual(len([w for w in client.writes() if w[0] == "playlistItems"]), 2)
        self.assertEqual(sorted(client.table.values()), ["K-Pop Song Rankings", "Top 10 K-Pop Shorts"])
        self.assertIn("It skips 4 video(s) that are not public", out)
        self.assertIn("Created 1 playlist(s). Added 2 video(s). Skipped 4 video(s) that are not public.", out)

    def test_apply_creates_no_playlist_when_no_public_video_qualifies(self):
        client = FakeYouTube(videos=[
            {"id": "d1", "title": "New K-Pop Releases (Dec 10, 2026) #Shorts", "privacy": "unlisted"},
            {"id": "p1", "title": "New K-Pop Releases (Dec 9, 2026) #Shorts", "privacy": "private"},
        ])
        plan = youtube_playlists.plan_organize(client)
        self.assertEqual(plan["missing_playlists"], [])
        self.assertEqual(plan["apply_units"], 0)
        outcome = youtube_playlists.apply_organize(client, plan)
        self.assertEqual(outcome, {"created": [], "added": [], "errors": []})
        self.assertEqual(client.writes(), [])

    def test_apply_refuses_a_non_public_row_that_reaches_it(self):
        client = _channel()
        plan = youtube_playlists.plan_organize(client)
        for row in plan["rows"]:
            if row["video_id"] == "d1":
                row["status"] = "add"
        plan["playlists"]["daily new k-pop releases"] = "PL1"
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = youtube_playlists.apply_organize(client, plan)
        self.assertNotIn("d1", outcome["added"])
        self.assertTrue(any("d1" in error for error in outcome["errors"]))
        self.assertNotIn("d1", client.items["PL1"])

    def test_cli_reports_missing_scope_without_a_traceback(self):
        err = io.StringIO()
        with mock.patch.object(sys, "argv", ["run.py", "playlists"]), \
             mock.patch.object(youtube_upload, "get_authenticated_service",
                               side_effect=youtube_upload.MissingScopeError("sign in again")), \
             contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            run.main()
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("Error: sign in again", err.getvalue())


if __name__ == "__main__":
    unittest.main()
