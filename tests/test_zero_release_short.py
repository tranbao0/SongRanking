"""Tests for target_date_only chart filtering and the zero-release daily Short."""

import contextlib
import csv
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import tests.context  # noqa: F401
from tests.context import add_channel, add_snapshot, add_video, make_db

import charts
from render import overlay, pipeline, zero_release_short
from shared import cache_cleanup, config, youtube_upload

_HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def setUpModule():
    resolve_date = charts.resolve_chart_target_date

    def resolve_with_fixture_date(*args, today=None, **kwargs):
        return resolve_date(*args, today=today or date(2026, 12, 8), **kwargs)

    patcher = mock.patch.object(charts, "resolve_chart_target_date", resolve_with_fixture_date)
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


def _probe_streams(mp4_path: Path) -> dict:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels,nb_frames",
            "-of", "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(res.stdout)


def _extract_frame(mp4_path: Path, t_sec: float, out_png: Path) -> Image.Image:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-ss", f"{t_sec:.3f}",
            "-i", str(mp4_path),
            "-frames:v", "1",
            str(out_png),
        ],
        check=True,
    )
    return Image.open(out_png).convert("RGB")


def _audio_rms_dbfs(mp4_path: Path, *, slice_sec: tuple[float, float] | None = None) -> float:
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-f", "s16le", "-ac", "2", "-ar", "48000", "pipe:1"],
        capture_output=True,
        check=True,
    )
    arr = np.frombuffer(res.stdout[: len(res.stdout) - (len(res.stdout) % 4)], dtype=np.int16).astype(np.float64).reshape(-1, 2) / 32768.0
    if len(arr) == 0:
        return -120.0
    if slice_sec is not None:
        lo, hi = slice_sec
        i0 = max(0, int(round(lo * 48000))) if lo >= 0 else max(0, len(arr) + int(round(lo * 48000)))
        i1 = len(arr) if hi == 0 else (min(len(arr), int(round(hi * 48000))) if hi > 0 else max(0, len(arr) + int(round(hi * 48000))))
        arr = arr[i0:i1]
    if len(arr) == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    return 20.0 * math.log10(max(rms, 1e-12))


class ZeroReleaseChartConfigAndFilteringTest(unittest.TestCase):
    def test_kpop_released_today_uses_target_date_only_and_empty_slate(self):
        defn = charts.load_definition("kpop_released_today")
        self.assertIs(defn.get("target_date_only"), True)
        self.assertIs(defn.get("empty_slate"), True)
        self.assertFalse(defn.get("latest_release_date_only", False))

    def test_kpop_released_today_returns_empty_on_target_date_without_walking_back(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn,
            "dec04mv0001",
            "UC_k",
            title="December Fourth (Official MV)",
            published_at="2026-12-04T09:00:00Z",
            song_id=1,
        )
        add_snapshot(conn, "dec04mv0001", "2026-12-06", 250_000)
        conn.commit()

        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot") as refresh:
            results = charts.compute_chart("kpop_released_today", target_date="2026-12-06")

        self.assertEqual(results, [])
        self.assertEqual(refresh.call_args.kwargs["video_ids"], [])

    def test_target_date_only_returns_strictly_matching_day_by_earliest_upload(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn, "dec04orig01", "UC_k", title="Old Song (Official MV)",
            published_at="2026-12-04T09:00:00Z", song_id=1,
        )
        add_video(
            conn, "dec06reup01", "UC_k", title="Old Song Live Clip",
            published_at="2026-12-06T09:00:00Z", song_id=1,
        )
        add_video(
            conn, "dec06new001", "UC_k", title="Brand New (Official MV)",
            published_at="2026-12-06T12:00:00Z", song_id=2,
        )
        add_video(
            conn, "dec07fut001", "UC_k", title="Tomorrow Song (Official MV)",
            published_at="2026-12-07T09:00:00Z", song_id=3,
        )
        for vid, views in (
            ("dec04orig01", 900_000),
            ("dec06reup01", 800_000),
            ("dec06new001", 120_000),
            ("dec07fut001", 999_000),
        ):
            add_snapshot(conn, vid, "2026-12-06", views)
        conn.commit()

        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot") as refresh:
            dec6 = charts.compute_chart("kpop_released_today", target_date=date(2026, 12, 6))
            dec4 = charts.compute_chart("kpop_released_today", target_date="2026-12-04")
            dec5 = charts.compute_chart("kpop_released_today", target_date="2026-12-05")

        self.assertEqual([r["id"] for r in dec6], ["dec06new001"])
        self.assertEqual([r["id"] for r in dec4], ["dec04orig01"])
        self.assertEqual(dec5, [])
        self.assertEqual(refresh.call_args.kwargs["video_ids"], [])

    def test_target_date_only_verify_live_does_not_fall_back_to_previous_day(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn, "dec04live01", "UC_k", title="Dec 4 Live (Official MV)",
            published_at="2026-12-04T09:00:00Z", song_id=1,
        )
        add_video(
            conn, "dec06synth1", "UC_k", title="Dec 6 Synthetic (Official MV)",
            published_at="2026-12-06T09:00:00Z", song_id=2,
        )
        add_snapshot(conn, "dec04live01", "2026-12-06", 500_000)
        add_snapshot(conn, "dec06synth1", "2026-12-06", 300_000)
        conn.commit()

        responses = {
            "https://www.youtube.com/watch?v=dec06synth1": {
                "views": 300_000, "contains_synthetic_media": True, "tags": [], "description": "",
            },
            "https://www.youtube.com/watch?v=dec04live01": {
                "views": 500_000, "contains_synthetic_media": False, "tags": [], "description": "",
            },
        }
        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch(
                 "charts.youtube_api.batch_fetch_metadata",
                 side_effect=lambda urls: {u: responses[u] for u in urls if u in responses},
             ):
            results = charts.compute_chart(
                "kpop_released_today", verify_live=True, target_date="2026-12-06",
            )

        self.assertEqual(results, [])

    def test_invalid_target_date_and_conflicting_flags_raise(self):
        with self.assertRaises(ValueError):
            charts.parse_target_date("2026/12/06")
        with self.assertRaises(ValueError):
            charts.parse_target_date("not-a-date")

        with tempfile.TemporaryDirectory() as tmp:
            bad_yaml = Path(tmp) / "charts.yaml"
            bad_yaml.write_text(
                "- name: conflicting_dates\n"
                "  genre: kpop\n"
                "  metric: cumulative\n"
                "  window_days: null\n"
                "  limit: 5\n"
                "  target_date_only: true\n"
                "  latest_release_date_only: true\n",
                encoding="utf-8",
            )
            with mock.patch.object(charts, "CHARTS_FILE", bad_yaml):
                with self.assertRaisesRegex(ValueError, "target_date_only"):
                    charts.load_definition("conflicting_dates")


class ZeroReleaseOverlayTest(unittest.TestCase):
    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json")

    def test_build_frame_overlay_renders_zero_of_zero_counter_inside_safe_zone(self):
        hdr_without = overlay.build_frame_overlay_image(
            self.style,
            header_title="NEW K-POP TODAY",
            header_date="DEC 6",
        )
        hdr_zero = overlay.build_frame_overlay_image(
            self.style,
            header_title="NEW K-POP TODAY",
            header_date="DEC 6",
            item_index=0,
            total_items=0,
        )

        hy = self.style["header"]["y"]
        hh = self.style["header"]["height"]
        margin_right = self.style["header"]["margin_right"]
        cw = self.style["canvas"]["width"]

        self.assertNotEqual(
            hdr_zero.crop((820, hy, cw - margin_right, hy + hh)).tobytes(),
            hdr_without.crop((820, hy, cw - margin_right, hy + hh)).tobytes(),
        )
        self.assertEqual(
            hdr_zero.crop((cw - margin_right + 1, hy, cw, hy + hh)).tobytes(),
            hdr_without.crop((cw - margin_right + 1, hy, cw, hy + hh)).tobytes(),
        )

    def test_three_row_zero_release_bar_stays_clear_of_youtube_right_rail(self):
        layers = zero_release_short.build_zero_release_bar_layers(self.style)
        content = np.array(layers["content_plane"])
        alpha = content[:, :, 3]
        ink_xs = np.where(alpha > 40)[1]
        self.assertGreater(len(ink_xs), 0)
        self.assertGreaterEqual(int(ink_xs.min()), 34)
        self.assertLessEqual(int(ink_xs.min()), 44)
        self.assertLessEqual(int(ink_xs.max()), 865)

        base_arr = np.array(layers["base_plane"])
        bar_mid_l = (layers["bar_top_l"] + layers["bar_bottom_l"]) // 2
        gold_xs = [
            x for x in range(30)
            if int(base_arr[bar_mid_l, x, 0]) > 220
            and int(base_arr[bar_mid_l, x, 1]) > 170
            and int(base_arr[bar_mid_l, x, 2]) < 70
            and int(base_arr[bar_mid_l, x, 3]) > 200
        ]
        self.assertEqual(gold_xs, list(range(0, 7)))
        self.assertGreater(
            int(base_arr[layers["bar_top_l"], 7, 0]),
            int(base_arr[bar_mid_l, 7, 0]) + 40,
        )

        settled = overlay._render_bar_transition_frame(layers, 1.0, mode="enter")
        composed = layers["base_plane"].copy()
        composed.alpha_composite(layers["content_plane"], (0, 0))
        self.assertEqual(settled.tobytes(), composed.tobytes())

    def test_custom_subtitle_omits_by_prefix_and_meta_text_omits_released_prefix(self):
        layers_custom = overlay._build_vertical_bar_layers(
            self.style,
            title="No New MVs Today",
            artist="IGNORED",
            release_date="2026.12.06",
            subtitle="Did I miss a song? Comment below!",
            meta_text="0 OFFICIAL RELEASES",
            title_fontsize=50,
            subtitle_fontsize=30,
        )
        layers_same = overlay._build_vertical_bar_layers(
            self.style,
            title="No New MVs Today",
            artist="",
            release_date="",
            subtitle="Did I miss a song? Comment below!",
            meta_text="0 OFFICIAL RELEASES",
            title_fontsize=50,
            subtitle_fontsize=30,
        )
        self.assertEqual(
            layers_custom["content_plane"].tobytes(),
            layers_same["content_plane"].tobytes(),
        )


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg and ffprobe are required for zero-release Short E2E tests")
class ZeroReleaseRendererE2ETest(unittest.TestCase):
    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_render_offline_synth_short_meets_specs_safe_zones_and_animation_beats(self):
        out_mp4 = self.root / "zero_release_offline.mp4"
        with mock.patch.object(
            zero_release_short, "_download_background_audio_section",
            side_effect=AssertionError("offline render must not touch the network"),
        ):
            zero_release_short.render_zero_release_short(
                self.style,
                out_mp4,
                target_date="2026-12-06",
                offline=True,
                codec=None,
            )

        self.assertTrue(out_mp4.is_file())
        info = _probe_streams(out_mp4)
        duration = float(info["format"]["duration"])
        self.assertAlmostEqual(duration, 7.5, delta=0.15)

        v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
        a_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
        self.assertEqual(v_stream["width"], 1080)
        self.assertEqual(v_stream["height"], 1920)
        self.assertEqual(v_stream["codec_name"], "h264")
        self.assertEqual(v_stream["r_frame_rate"], "30/1")
        self.assertEqual(a_stream["codec_name"], "aac")
        self.assertEqual(int(a_stream["sample_rate"]), 48000)
        self.assertEqual(int(a_stream["channels"]), 2)

        rms_db = _audio_rms_dbfs(out_mp4)
        self.assertGreater(rms_db, -35.0)
        self.assertLess(rms_db, -4.0)

        f_enter = np.array(_extract_frame(out_mp4, 0.35, self.root / "f_enter.png"))
        f_hold = np.array(_extract_frame(out_mp4, 1.65, self.root / "f_hold.png"))
        f_blink = np.array(_extract_frame(out_mp4, 2.00, self.root / "f_blink.png"))
        f_tear = np.array(_extract_frame(out_mp4, 2.75, self.root / "f_tear.png"))
        # Sample just before the 0.50s fade-out begins (6.966s) to verify the bar exit state.
        f_exit = np.array(_extract_frame(out_mp4, 6.95, self.root / "f_exit.png"))

        outer_px = f_hold[150, 200]
        stage_px = f_hold[834, 180]
        self.assertLess(int(outer_px[0]), 30)
        self.assertGreater(int(stage_px[2]), int(outer_px[2]) + 30)

        cw = self.style["canvas"]["width"]
        hdr = self.style["header"]
        bar = self.style["bar"]
        self.assertGreaterEqual(hdr["y"], 395)
        self.assertLessEqual(hdr["y"] + hdr["height"], 495)
        self.assertEqual(hdr["spine_x"], 0)
        self.assertEqual(hdr["spine_width"], 7)
        self.assertEqual(hdr["margin_left"], 36)
        self.assertEqual(hdr["margin_right"], 36)
        self.assertEqual(bar["spine_x"], 0)
        self.assertEqual(bar["spine_width"], 7)
        self.assertEqual(bar["margin_left"], 36)
        self.assertEqual(bar["right_safe_pad"], 215)

        def _is_gold_yuv420(px):
            # 7 px gold spine spans x=0..6; in yuv420p x=6 shares its 2x2 chroma cell with dark x=7.
            return int(px[0]) > 200 and int(px[1]) > 165 and (int(px[0]) - int(px[2])) > 75

        hdr_mid_y = hdr["y"] + hdr["height"] // 2
        bar_mid_y = bar["y"] + bar["solid_height"] // 2
        hdr_gold_xs = [x for x in range(30) if _is_gold_yuv420(f_hold[hdr_mid_y, x])]
        bar_gold_xs = [x for x in range(30) if _is_gold_yuv420(f_hold[bar_mid_y, x])]
        self.assertEqual(hdr_gold_xs, list(range(0, 7)))
        self.assertEqual(bar_gold_xs, list(range(0, 7)))
        for px in (f_hold[hdr_mid_y, 0], f_hold[hdr_mid_y, 3], f_hold[bar_mid_y, 0], f_hold[bar_mid_y, 3]):
            self.assertGreater(int(px[0]), 210)
            self.assertGreater(int(px[1]), 165)
            self.assertLess(int(px[2]), 80)

        self.assertEqual(cw - hdr["margin_right"], 1044)
        bar_layers = zero_release_short.build_zero_release_bar_layers(self.style)
        bar_ink_xs = np.where(np.array(bar_layers["content_plane"])[:, :, 3] > 40)[1]
        self.assertGreaterEqual(int(bar_ink_xs.min()), 34)
        self.assertLessEqual(int(bar_ink_xs.min()), 44)
        self.assertLessEqual(int(bar_ink_xs.max()), 865)

        eye_band_hold = f_hold[805:840, 480:600]
        eye_band_blink = f_blink[805:840, 480:600]
        white_hold = int(np.sum((eye_band_hold[:, :, 0] > 200) & (eye_band_hold[:, :, 1] > 200) & (eye_band_hold[:, :, 2] > 200)))
        white_blink = int(np.sum((eye_band_blink[:, :, 0] > 200) & (eye_band_blink[:, :, 1] > 200) & (eye_band_blink[:, :, 2] > 200)))
        self.assertLess(white_blink, white_hold * 0.6)

        lower_cheek_hold = f_hold[870:920, 575:610]
        lower_cheek_tear = f_tear[870:920, 575:610]
        cyan_hold = int(np.sum((lower_cheek_hold[:, :, 0] < 70) & (lower_cheek_hold[:, :, 1] > 165) & (lower_cheek_hold[:, :, 2] > 210)))
        cyan_tear = int(np.sum((lower_cheek_tear[:, :, 0] < 70) & (lower_cheek_tear[:, :, 1] > 165) & (lower_cheek_tear[:, :, 2] > 210)))
        self.assertGreater(cyan_tear, cyan_hold + 25)

        self.assertGreater(float(np.mean(np.abs(f_enter.astype(float) - f_hold.astype(float)))), 1.0)
        bar_y0, bar_y1 = bar["y"], bar["y"] + bar["solid_height"]
        bar_exit_diff = float(np.mean(np.abs(f_exit[bar_y0:bar_y1].astype(float) - f_hold[bar_y0:bar_y1].astype(float))))
        self.assertGreater(bar_exit_diff, 5.0)
        self.assertGreater(int(f_exit[834, 180, 2]), int(outer_px[2]) + 30)

        base_canvas = zero_release_short.build_base_canvas(self.style, target_date="2026-12-06")
        slate_exit = np.array(zero_release_short.render_slate_frame(base_canvas, bar_layers, self.style, 7.38, 7.5))
        seal_diff_exit = float(np.mean(np.abs(slate_exit[660:1010, 360:720].astype(float) - np.array(zero_release_short.STAGE_GROUND_RGB))))
        seal_diff_hold = float(np.mean(np.abs(f_hold[660:1010, 360:720].astype(float) - np.array(zero_release_short.STAGE_GROUND_RGB))))
        self.assertLess(seal_diff_exit, seal_diff_hold * 0.35)

        n_frames = int(v_stream["nb_frames"])
        luma_by_pos = {}
        for tag, idx in (("first", 0), ("mid", n_frames // 2), ("last", n_frames - 1)):
            png = self.root / f"edge_{tag}.png"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(out_mp4), "-vf", f"select=eq(n\\,{idx})", "-vsync", "0", "-frames:v", "1", str(png)],
                check=True,
            )
            luma_by_pos[tag] = float(np.mean(np.array(Image.open(png).convert("L"), dtype=np.float64)))
        self.assertLess(luma_by_pos["first"], 5.0, f"first frame not near black: luma={luma_by_pos['first']:.2f}")
        self.assertLess(luma_by_pos["last"], 5.0, f"last frame not near black: luma={luma_by_pos['last']:.2f}")
        self.assertGreater(luma_by_pos["mid"], 20.0, f"mid frame unexpectedly dark: luma={luma_by_pos['mid']:.2f}")

        mid_db = _audio_rms_dbfs(out_mp4, slice_sec=(3.5, 4.0))
        self.assertGreater(mid_db, -30.0)
        self.assertLess(_audio_rms_dbfs(out_mp4, slice_sec=(0.0, 0.05)), mid_db - 14.0)
        self.assertLess(_audio_rms_dbfs(out_mp4, slice_sec=(-0.05, 0.0)), mid_db - 14.0)

    def test_render_mixes_local_cached_background_audio_and_falls_back_on_corrupt_file(self):
        local_bg = self.root / "local_bg.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4", "-ac", "2", "-c:a", "pcm_s16le", str(local_bg)],
            check=True,
        )
        out_cached = self.root / "zero_release_cached.mp4"

        with mock.patch.object(
            zero_release_short, "_download_background_audio_section",
            side_effect=AssertionError("cached audio file must not trigger download"),
        ), mock.patch.object(
            zero_release_short, "synthesize_chime_wav",
            side_effect=AssertionError("valid cached audio must not trigger synth fallback"),
        ):
            zero_release_short.render_zero_release_short(
                self.style,
                out_cached,
                target_date="2026-12-06",
                duration=2.0,
                background_audio_path=local_bg,
                codec=None,
            )

        info = _probe_streams(out_cached)
        self.assertAlmostEqual(float(info["format"]["duration"]), 2.0, delta=0.15)
        self.assertGreater(_audio_rms_dbfs(out_cached), -35.0)
        mid_db = _audio_rms_dbfs(out_cached, slice_sec=(0.8, 1.0))
        self.assertGreater(mid_db, -30.0)
        self.assertLess(_audio_rms_dbfs(out_cached, slice_sec=(0.0, 0.05)), mid_db - 14.0)
        self.assertLess(_audio_rms_dbfs(out_cached, slice_sec=(-0.05, 0.0)), mid_db - 14.0)

        corrupt_bg = self.root / "corrupt.m4a"
        corrupt_bg.write_bytes(b"not valid audio data")
        out_fallback = self.root / "zero_release_fallback.mp4"
        zero_release_short.render_zero_release_short(
            self.style,
            out_fallback,
            target_date="2026-12-06",
            duration=2.0,
            background_audio_path=corrupt_bg,
            codec=None,
        )
        self.assertTrue(out_fallback.is_file())
        self.assertGreater(_audio_rms_dbfs(out_fallback), -35.0)

    def test_cache_cleanup_preserves_zero_release_background_audio(self):
        clips_dir = self.root / "clips"
        raw_dir = clips_dir / "raw"
        audio_dir = clips_dir / "audio"
        data_dir = self.root / "data"
        charts_dir = data_dir / "charts"
        for d in (raw_dir, audio_dir, charts_dir):
            d.mkdir(parents=True, exist_ok=True)
        bg_file = audio_dir / "zero_release_bg.m4a"
        bg_file.write_bytes(b"audio-bytes")
        meta_file = audio_dir / "zero_release_bg.m4a.meta.json"
        meta_file.write_text('{"audio_url":"https://www.youtube.com/watch?v=Ri8WF0yGjp8","audio_start":0.0}', encoding="utf-8")

        plan = cache_cleanup.plan_cleanup(
            clips_dir=clips_dir,
            raw_cache_dir=raw_dir,
            data_dir=data_dir,
            charts_dir=charts_dir,
            songs_csv=data_dir / "songs.csv",
            include_finals=True,
            temp_dirs=[],
            staging_grace_seconds=0.0,
        )
        scheduled = {item.path.resolve() for item in plan.deletion_items}
        self.assertNotIn(bg_file.resolve(), scheduled)
        self.assertNotIn(meta_file.resolve(), scheduled)


class ZeroReleasePipelineAndUploaderTest(unittest.TestCase):
    def test_pipeline_renders_zero_release_short_and_writes_empty_csv_without_gemini(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            charts_dir = root / "charts"
            clips_dir = root / "clips"
            charts_dir.mkdir()
            clips_dir.mkdir()

            render_calls = []

            def fake_render(style, output_path, **kwargs):
                render_calls.append((style, Path(output_path), kwargs))
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                Path(output_path).write_bytes(b"fake-mp4")
                return Path(output_path)

            with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
                 mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
                 mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
                 mock.patch.object(pipeline, "detect_hw_encoder", return_value=None), \
                 mock.patch("charts.compute_chart", return_value=[]) as compute_mock, \
                 mock.patch("shared.title_cleaner.clean_titles", side_effect=AssertionError("must not call Gemini")), \
                 mock.patch("render.zero_release_short.render_zero_release_short", side_effect=fake_render):
                with contextlib.redirect_stdout(io.StringIO()):
                    pipeline.run_pipeline(
                        chart_name="kpop_released_today",
                        target_date="2026-12-06",
                    )

            compute_mock.assert_called_once_with(
                "kpop_released_today",
                limit=None,
                verify_live=True,
                target_date=date(2026, 12, 6),
            )
            self.assertEqual(len(render_calls), 1)
            _, out_path, kwargs = render_calls[0]
            self.assertEqual(out_path, clips_dir / "kpop_released_today" / "final_compilation.mp4")
            self.assertEqual(kwargs["target_date"], date(2026, 12, 6))
            self.assertEqual(kwargs["header_title"], "NEW K-POP TODAY")

            csv_path = charts_dir / "kpop_released_today.csv"
            self.assertTrue(csv_path.is_file())
            with open(csv_path, encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertIn("rank", reader.fieldnames)
                self.assertIn("title", reader.fieldnames)
                self.assertEqual(list(reader), [])

    def test_youtube_upload_handles_empty_kpop_released_today_csv_with_default_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            charts_dir = root / "charts"
            charts_dir.mkdir()
            csv_path = charts_dir / "kpop_released_today.csv"
            csv_path.write_text("rank,title,artist,url\n", encoding="utf-8")
            mp4_path = root / "final_compilation.mp4"
            mp4_path.write_bytes(b"fake-video-bytes")

            lines = youtube_upload.build_tracklist_lines(
                csv_path,
                chart_name="kpop_released_today",
            )
            self.assertEqual(lines, [])

            preview = youtube_upload.upload_video(
                mp4_path,
                tracklist_csv=csv_path,
                chart_name="kpop_released_today",
                target_date="2026-12-06",
                dry_run=True,
            )
            snippet = preview["body"]["snippet"]
            self.assertEqual(
                snippet["title"],
                "New K-Pop Releases (Dec 6, 2026) - No New MVs #Shorts",
            )
            self.assertLessEqual(len(snippet["title"]), youtube_upload.MAX_TITLE_CHARS)
            self.assertEqual(
                snippet["description"],
                "No new official K-pop music videos or live clips released on Dec 6, 2026. "
                "Did I miss a song? Comment below!\n\n"
                "#kpop #shorts #newkpop",
            )
            self.assertEqual(preview["chapter_count"], 0)

            custom = youtube_upload.upload_video(
                mp4_path,
                title="Custom Empty Title #Shorts",
                description="Custom quiet day note.",
                tracklist_csv=csv_path,
                chart_name="kpop_released_today",
                target_date="2026-12-06",
                dry_run=True,
            )
            self.assertEqual(custom["body"]["snippet"]["title"], "Custom Empty Title #Shorts")
            self.assertEqual(custom["body"]["snippet"]["description"], "Custom quiet day note.")

    def test_cli_chart_date_and_upload_empty_day_args(self):
        import run as run_cli

        with mock.patch.object(run_cli, "ensure_yt_dlp_up_to_date"), \
             mock.patch.object(run_cli, "run_pipeline") as pipe_mock, \
             mock.patch.object(sys, "argv", ["run.py", "chart", "--name", "kpop_released_today", "--date", "2026-12-06"]):
            run_cli.main()
        self.assertEqual(pipe_mock.call_args.kwargs["target_date"], date(2026, 12, 6))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "kpop_released_today.csv"
            csv_path.write_text("rank,title,artist,url\n", encoding="utf-8")
            mp4_path = root / "slate.mp4"
            mp4_path.write_bytes(b"mp4-bytes")
            buf = io.StringIO()
            with mock.patch.object(
                sys, "argv",
                [
                    "run.py", "upload", str(mp4_path),
                    "--tracklist-csv", str(csv_path),
                    "--chart-name", "kpop_released_today",
                    "--date", "2026-12-06",
                    "--dry-run",
                ],
            ), contextlib.redirect_stdout(buf):
                run_cli.main()
            payload = json.loads(buf.getvalue())
            self.assertEqual(
                payload["body"]["snippet"]["title"],
                "New K-Pop Releases (Dec 6, 2026) - No New MVs #Shorts",
            )


class ZeroReleaseEdgeCasesTest(unittest.TestCase):
    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_hw_encoder_broken_pipe_falls_back_to_cpu_and_preserves_state_on_total_failure(self):
        out_mp4 = self.root / "final_compilation.mp4"
        seen_cmds = []

        class _FailingPipeProc:
            def __init__(self, cmd):
                self.cmd = cmd
                self.stdin = mock.MagicMock()
                self.stdin.write.side_effect = BrokenPipeError("hw init failed")
                self.stderr = io.BytesIO(b"h264_nvenc init failed")
                self._rc = 1

            def poll(self):
                return self._rc

            def wait(self):
                return self._rc

            def kill(self):
                pass

        class _SuccessProc:
            def __init__(self, cmd):
                self.cmd = cmd
                self.stdin = mock.MagicMock()
                self.stderr = io.BytesIO(b"")
                self._rc = 0
                Path(cmd[-1]).write_bytes(b"valid-cpu-mp4-bytes")

            def poll(self):
                return self._rc

            def wait(self):
                return self._rc

            def kill(self):
                pass

        def fake_popen(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            if "h264_nvenc" in cmd:
                return _FailingPipeProc(cmd)
            return _SuccessProc(cmd)

        with mock.patch.object(zero_release_short.subprocess, "Popen", side_effect=fake_popen):
            zero_release_short.render_zero_release_short(
                self.style,
                out_mp4,
                target_date="2026-12-06",
                duration=0.1,
                codec="h264_nvenc",
                offline=True,
            )

        self.assertEqual(len(seen_cmds), 2)
        self.assertIn("h264_nvenc", seen_cmds[0])
        self.assertIn("libx264", seen_cmds[1])
        self.assertEqual(out_mp4.read_bytes(), b"valid-cpu-mp4-bytes")
        self.assertEqual(list(self.root.glob("*.tmp.mp4")), [])

        charts_dir = self.root / "charts"
        clips_dir = self.root / "clips"
        charts_dir.mkdir()
        clips_dir.mkdir()
        csv_path = charts_dir / "kpop_released_today.csv"
        prior_csv = "rank,title,artist,url,release_date\n1,Yesterday Song,Artist,https://youtu.be/abcdefghijk,2026.12.05\n"
        csv_path.write_text(prior_csv, encoding="utf-8")
        prior_mp4 = clips_dir / "kpop_released_today" / "final_compilation.mp4"
        prior_mp4.parent.mkdir(parents=True)
        prior_mp4.write_bytes(b"prior-valid-mp4")

        with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
             mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
             mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
             mock.patch.object(pipeline, "detect_hw_encoder", return_value=None), \
             mock.patch("charts.compute_chart", return_value=[]), \
             mock.patch.object(zero_release_short, "_resolve_background_audio", return_value=(None, False)), \
             mock.patch.object(zero_release_short.subprocess, "Popen", side_effect=lambda cmd, **kw: _FailingPipeProc(cmd)):
            with self.assertRaises(RuntimeError):
                with contextlib.redirect_stdout(io.StringIO()):
                    pipeline.run_pipeline(chart_name="kpop_released_today", target_date="2026-12-06")

        self.assertEqual(csv_path.read_text(encoding="utf-8"), prior_csv)
        self.assertEqual(prior_mp4.read_bytes(), b"prior-valid-mp4")
        self.assertEqual(list(prior_mp4.parent.glob("*.tmp.mp4")), [])

    def test_presliced_audio_cache_does_not_reapply_nonzero_audio_start(self):
        cache_wav = self.root / "cached_slice.wav"
        zero_release_short.synthesize_chime_wav(cache_wav, duration=10.0)
        custom_style = json.loads(json.dumps(self.style))
        custom_style["empty_slate"]["audio_cache_path"] = str(cache_wav)
        custom_style["empty_slate"]["audio_start"] = 20.0

        seen_starts = []

        def spy_prepare(audio_path, out_wav, **kwargs):
            seen_starts.append(kwargs.get("audio_start"))
            zero_release_short.synthesize_chime_wav(out_wav, duration=kwargs["duration"])
            return True

        out_mp4 = self.root / "out.mp4"

        class _OkProc:
            def __init__(self, cmd):
                self.stdin = mock.MagicMock()
                self.stderr = io.BytesIO(b"")
                Path(cmd[-1]).write_bytes(b"ok")

            def poll(self):
                return 0

            def wait(self):
                return 0

        with mock.patch.object(zero_release_short, "_prepare_cached_audio_wav", side_effect=spy_prepare), \
             mock.patch.object(zero_release_short.subprocess, "Popen", side_effect=lambda cmd, **kw: _OkProc(cmd)):
            zero_release_short.render_zero_release_short(
                custom_style,
                out_mp4,
                target_date="2026-12-06",
                duration=0.1,
                offline=True,
            )

        self.assertEqual(seen_starts, [0.0])

    def test_background_audio_download_tries_guest_before_cookies(self):
        cache_path = self.root / "audio" / "zero_release_bg.m4a"
        attempt_args = []

        def fake_run_attempt(*args):
            attempt_args.append(list(args))
            if any("cookies" in str(a) for a in args):
                out_idx = args.index("-o") + 1
                dl_file = Path(str(args[out_idx]).replace("%(ext)s", "m4a"))
                dl_file.write_bytes(b"downloaded-audio")
                return subprocess.CompletedProcess(list(args), 0, "", "")
            return subprocess.CompletedProcess(
                list(args), 1, "", "ERROR: Sign in to confirm you're not a bot",
            )

        def fake_ff(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"transcoded-m4a")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(zero_release_short.ytdlp_throttle, "run_attempt", side_effect=fake_run_attempt), \
             mock.patch.object(zero_release_short.ytdlp_throttle, "cookie_args", return_value=["--cookies-from-browser", "edge"]), \
             mock.patch.object(zero_release_short.subprocess, "run", side_effect=fake_ff):
            result = zero_release_short._download_background_audio_section(
                cache_path,
                "https://www.youtube.com/watch?v=Ri8WF0yGjp8",
            )

        self.assertEqual(result, cache_path)
        self.assertGreaterEqual(len(attempt_args), 2)
        self.assertFalse(any("cookies" in str(a) for a in attempt_args[0]))
        self.assertTrue(any("--cookies-from-browser" == str(a) for a in attempt_args[-1]))

    def test_target_date_only_verify_live_raises_on_lookup_failure(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn, "dec06real01", "UC_k", title="Real Release (Official MV)",
            published_at="2026-12-06T09:00:00Z", song_id=1,
        )
        add_snapshot(conn, "dec06real01", "2026-12-06", 200_000)
        conn.commit()

        bot_err = subprocess.CalledProcessError(
            1, ["yt-dlp"], stderr="ERROR: [youtube] dec06real01: Sign in to confirm you're not a bot",
        )
        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot, "take_snapshot"), \
             mock.patch.object(config, "youtube_api_key", return_value=""), \
             mock.patch("shared.metadata.fetch_metadata", side_effect=bot_err):
            with self.assertRaisesRegex(RuntimeError, "Live verification"):
                charts.compute_chart("kpop_released_today", verify_live=True, target_date="2026-12-06")

    def test_pipeline_offline_and_fallback_filter_stale_prior_date_csv(self):
        charts_dir = self.root / "charts"
        clips_dir = self.root / "clips"
        charts_dir.mkdir()
        clips_dir.mkdir()
        csv_path = charts_dir / "kpop_released_today.csv"
        csv_path.write_text(
            "rank,title,artist,url,peak,is_new_entry,start,end,years_on_chart,release_date,last_views,last_rank,views_baseline,views_baseline_at,title_cleaned\n"
            "1,Dec 5 Hit,Artist,https://www.youtube.com/watch?v=abcdefghijk,,false,00:01:00,00:01:15,1,2026.12.05,50000,,,,true\n",
            encoding="utf-8",
        )

        with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
             mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
             mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
             mock.patch("charts.compute_chart", side_effect=RuntimeError("Live verification lookup failed")), \
             mock.patch("render.zero_release_short.render_zero_release_short", side_effect=AssertionError("must not render fake empty slate")), \
             mock.patch.object(pipeline, "pre_fetch_all", side_effect=AssertionError("must not render stale Dec 5 rows")):
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(chart_name="kpop_released_today", target_date="2026-12-06")

        with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
             mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
             mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
             mock.patch("render.zero_release_short.render_zero_release_short", side_effect=AssertionError("must not render empty slate from stale non-empty CSV")), \
             mock.patch.object(pipeline, "pre_fetch_all", side_effect=AssertionError("must not render stale Dec 5 rows")):
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(chart_name="kpop_released_today", target_date="2026-12-06", offline=True)

    def test_youtube_upload_rejects_non_empty_unranked_csv_for_empty_slate_chart(self):
        csv_path = self.root / "kpop_released_today.csv"
        csv_path.write_text(
            "rank,title,artist,url\n"
            ",Offchart Song,Some Artist,https://www.youtube.com/watch?v=abcdefghijk\n",
            encoding="utf-8",
        )
        mp4_path = self.root / "video.mp4"
        mp4_path.write_bytes(b"mp4-bytes")

        with self.assertRaisesRegex(ValueError, "no active ranked rows"):
            youtube_upload.build_tracklist_lines(csv_path, chart_name="kpop_released_today")

        with self.assertRaisesRegex(ValueError, "no active ranked rows"):
            youtube_upload.upload_video(
                mp4_path,
                tracklist_csv=csv_path,
                chart_name="kpop_released_today",
                target_date="2026-12-06",
                dry_run=True,
            )

    def test_unsnapshotted_target_day_release_raises_when_snapshot_lookup_fails(self):
        conn = make_db(keep_open=True)
        self.addCleanup(conn.really_close)
        add_channel(conn, "UC_k", genre="kpop", display_name="K-Pop Label")
        add_video(
            conn, "dec06nosnap", "UC_k", title="Fresh Unsnapshotted (Official MV)",
            published_at="2026-12-06T09:00:00Z", song_id=1,
        )
        conn.commit()

        bot_err = subprocess.CalledProcessError(
            1, ["yt-dlp"], stderr="ERROR: [youtube] dec06nosnap: Sign in to confirm you're not a bot",
        )
        with mock.patch.object(charts.db, "get_connection", return_value=conn), \
             mock.patch.object(charts.snapshot.db, "get_connection", return_value=conn), \
             mock.patch.object(config, "youtube_api_key", return_value=""), \
             mock.patch("shared.metadata.fetch_metadata", side_effect=bot_err):
            with self.assertRaisesRegex(RuntimeError, "Live verification"):
                charts.compute_chart("kpop_released_today", verify_live=True, target_date="2026-12-06")

    def test_upload_rejects_zero_byte_and_headerless_csv_for_empty_slate_chart(self):
        mp4_path = self.root / "video.mp4"
        mp4_path.write_bytes(b"mp4-bytes")

        for name, content in (("zero.csv", ""), ("no_rank_header.csv", "title,artist,url\n")):
            csv_path = self.root / name
            csv_path.write_text(content, encoding="utf-8")
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "no active ranked rows"):
                    youtube_upload.build_tracklist_lines(csv_path, chart_name="kpop_released_today")
                with self.assertRaisesRegex(ValueError, "no active ranked rows"):
                    youtube_upload.upload_video(
                        mp4_path,
                        tracklist_csv=csv_path,
                        chart_name="kpop_released_today",
                        target_date="2026-12-06",
                        dry_run=True,
                    )

    def test_pipeline_offline_empty_csv_checks_date_and_rejects_inactive_only_csv(self):
        charts_dir = self.root / "charts"
        clips_dir = self.root / "clips"
        charts_dir.mkdir()
        clips_dir.mkdir()

        def fake_render(style, output_path, **kwargs):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"fake-mp4")
            return Path(output_path)

        with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
             mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
             mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
             mock.patch.object(pipeline, "detect_hw_encoder", return_value=None), \
             mock.patch("charts.compute_chart", return_value=[]), \
             mock.patch("render.zero_release_short.render_zero_release_short", side_effect=fake_render):
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(chart_name="kpop_released_today", target_date="2026-12-06")

        with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
             mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
             mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
             mock.patch("render.zero_release_short.render_zero_release_short", side_effect=AssertionError("must not render Dec 7 from Dec 6 empty CSV")):
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(chart_name="kpop_released_today", target_date="2026-12-07", offline=True)

        for call_kwargs in (
            {"chart_name": "kpop_released_today", "target_date": "2026-12-06", "offline": True},
            {"csv_file": str(charts_dir / "kpop_released_today.csv"), "offline": True},
        ):
            with self.subTest(call_kwargs=call_kwargs):
                with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
                     mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
                     mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
                     mock.patch.object(pipeline, "detect_hw_encoder", return_value=None), \
                     mock.patch("render.zero_release_short.render_zero_release_short", side_effect=fake_render) as render_mock:
                    with contextlib.redirect_stdout(io.StringIO()):
                        pipeline.run_pipeline(**call_kwargs)
                self.assertEqual(render_mock.call_count, 1)

        csv_path = charts_dir / "kpop_released_today.csv"
        csv_path.write_text(
            "rank,title,artist,url,peak,is_new_entry,start,end,years_on_chart,release_date,last_views,last_rank,views_baseline,views_baseline_at,title_cleaned\n"
            ",Offchart Song,Artist,https://www.youtube.com/watch?v=abcdefghijk,,false,00:01:00,00:01:15,1,2026.12.06,50000,,,,true\n",
            encoding="utf-8",
        )
        with mock.patch.object(config, "CHARTS_DIR", charts_dir), \
             mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)), \
             mock.patch.object(pipeline, "_select_backend", return_value=(lambda u: {}, lambda *a, **k: [])), \
             mock.patch("render.zero_release_short.render_zero_release_short", side_effect=AssertionError("must not render empty slate from inactive-only CSV")):
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(csv_file=str(csv_path), offline=True)

    def test_flush_left_spine_margins_and_pill_clearance(self):
        cw = self.style["canvas"]["width"]
        hdr = self.style["header"]
        bar = self.style["bar"]
        self.assertGreaterEqual(hdr["y"], 395)
        self.assertLessEqual(hdr["y"] + hdr["height"], 495)
        for section in (hdr, bar):
            self.assertEqual(section["spine_x"], 0)
            self.assertEqual(section["spine_width"], 7)
            self.assertEqual(section["margin_left"], 36)
        self.assertEqual(hdr["margin_right"], 36)
        self.assertEqual(cw - hdr["margin_right"], 1044)
        self.assertEqual(bar["right_safe_pad"], 215)
        self.assertEqual(cw - bar["right_safe_pad"], 865)

        base_canvas = zero_release_short.build_base_canvas(self.style, target_date="2026-12-06")
        bar_layers = zero_release_short.build_zero_release_bar_layers(self.style)
        frame = np.array(
            zero_release_short.render_slate_frame(base_canvas, bar_layers, self.style, 1.65, 7.5, seal_scale=2)
        )

        def _is_gold_rgb(px):
            return int(px[0]) > 210 and int(px[1]) > 165 and int(px[2]) < 80

        hdr_mid_y = hdr["y"] + hdr["height"] // 2
        bar_mid_y = bar["y"] + bar["solid_height"] // 2
        self.assertEqual([x for x in range(30) if _is_gold_rgb(frame[hdr_mid_y, x])], list(range(0, 7)))
        self.assertEqual([x for x in range(30) if _is_gold_rgb(frame[bar_mid_y, x])], list(range(0, 7)))
        self.assertGreater(int(frame[hdr["y"], 7, 0]), int(frame[hdr_mid_y, 7, 0]) + 40)
        self.assertGreater(int(frame[bar["y"], 7, 0]), int(frame[bar_mid_y, 7, 0]) + 40)

    def test_audio_cache_refreshes_on_config_change_and_reuses_when_unchanged_or_offline(self):
        cache_path = self.root / "audio" / "zero_release_bg.m4a"
        cache_path.parent.mkdir(parents=True)
        cache_path.write_bytes(b"initial-audio")
        meta_path = cache_path.with_name(f"{cache_path.name}.meta.json")
        meta_path.write_text(
            json.dumps({"audio_url": "https://www.youtube.com/watch?v=Ri8WF0yGjp8", "audio_start": 0.0}),
            encoding="utf-8",
        )

        custom_style = json.loads(json.dumps(self.style))
        custom_style["empty_slate"]["audio_cache_path"] = str(cache_path)

        with mock.patch.object(
            zero_release_short, "_download_background_audio_section",
            side_effect=AssertionError("unchanged cache key must not re-download"),
        ):
            resolved, is_presliced = zero_release_short._resolve_background_audio(custom_style, offline=False)
        self.assertEqual((resolved, is_presliced), (cache_path, True))

        custom_style["empty_slate"]["audio_start"] = 12.5
        dl_calls = []

        def fake_dl(path, url, *, audio_start=0.0, **kwargs):
            dl_calls.append((path, url, audio_start))
            return path

        with mock.patch.object(zero_release_short, "_download_background_audio_section", side_effect=fake_dl):
            resolved, is_presliced = zero_release_short._resolve_background_audio(custom_style, offline=False)
        self.assertEqual((resolved, is_presliced), (cache_path, True))
        self.assertEqual(dl_calls, [(cache_path, "https://www.youtube.com/watch?v=Ri8WF0yGjp8", 12.5)])

        with mock.patch.object(
            zero_release_short, "_download_background_audio_section",
            side_effect=AssertionError("offline mode must not download"),
        ):
            resolved, is_presliced = zero_release_short._resolve_background_audio(custom_style, offline=True)
        self.assertEqual((resolved, is_presliced), (cache_path, True))

    def test_prepare_cached_audio_wav_uses_qsin_afade_curves(self):
        src_audio = self.root / "src.m4a"
        src_audio.write_bytes(b"audio")
        out_wav = self.root / "out.wav"
        seen_cmds = []

        def fake_run(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            out_wav.write_bytes(b"\x00" * 64)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(zero_release_short.subprocess, "run", side_effect=fake_run):
            ok = zero_release_short._prepare_cached_audio_wav(src_audio, out_wav, duration=7.5)

        self.assertTrue(ok)
        af = seen_cmds[0][seen_cmds[0].index("-af") + 1]
        self.assertIn("afade=t=in:st=0:d=0.350:curve=qsin", af)
        self.assertIn("afade=t=out:st=6.500:d=1.000:curve=qsin", af)


if __name__ == "__main__":
    unittest.main()
