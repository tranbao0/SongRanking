import contextlib
import copy
import csv
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from . import context
from render import encoding, overlay, pipeline
from shared import cache_cleanup, config, youtube_upload

_TEST_CONTEXT = context

_HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _make_rich_test_mp4(
    out_path: str | Path,
    *,
    duration: float = 15.0,
    width: int = 640,
    height: int = 360,
    fps: int = 30,
    color: str = "0x243b6b",
    freq: float = 440.0,
    drop_at: float | None = None,
) -> Path:
    """Create a real H.264 + 48 kHz stereo AAC MP4 for FFmpeg E2E tests."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sr = 48000
    n = max(1, int(round(duration * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)

    if drop_at is not None:
        # Quiet pre-chorus before `drop_at`, loud rhythmic chorus drop at `drop_at`.
        pre = t < drop_at
        post = ~pre
        env = np.where(pre, 0.08, 0.62)
        kick_t = np.maximum(0.0, t - drop_at)
        beat_phase = np.mod(kick_t, 0.5)
        kick = np.where(post, 0.35 * np.exp(-beat_phase / 0.045) * np.sin(2.0 * math.pi * 65.0 * beat_phase), 0.0)
        sig = env * np.sin(2.0 * math.pi * freq * t) + kick
    else:
        sig = 0.35 * np.sin(2.0 * math.pi * freq * t) + 0.12 * np.sin(2.0 * math.pi * (freq * 1.5) * t)

    sig = np.clip(sig, -0.95, 0.95)
    pcm = np.round(sig * 32767.0).astype("<i2")
    stereo = np.stack([pcm, pcm], axis=1)

    wav_path = out.with_suffix(".wav")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())

    try:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"color=c={color}:s={width}x{height}:r={fps}:d={duration:.3f}",
                "-i", str(wav_path),
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", str(sr), "-ac", "2", "-b:a", "128k",
                "-shortest",
                str(out),
            ],
            check=True,
        )
    finally:
        wav_path.unlink(missing_ok=True)
    return out


def _extract_audio_rms_window(media_path: str | Path, start_s: float, dur_s: float) -> float:
    res = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
            "-i", str(media_path),
            "-vn", "-f", "s16le", "-ac", "2", "-ar", "48000", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    samples = np.frombuffer(res.stdout, dtype="<i2").astype(np.float64) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


def _probe_video_info(media_path: str | Path) -> dict:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,width,height,sample_rate,channels",
            "-of", "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def _extract_frame_rgb(media_path: str | Path, timestamp_s: float) -> Image.Image:
    res = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-ss", f"{timestamp_s:.3f}",
            "-i", str(media_path),
            "-frames:v", "1",
            "-f", "image2pipe", "-vcodec", "png", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return Image.open(io.BytesIO(res.stdout)).convert("RGB")


class StyleConfigBookendsTest(unittest.TestCase):
    def test_landscape_style_enables_bookends_and_shorts_disables_them(self):
        from render import bookends

        landscape_style = overlay.load_style(config.TEMPLATES_DIR / "style.json")
        shorts_style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json")

        self.assertTrue(bookends.is_bookends_enabled(landscape_style))
        self.assertIn("bookends", landscape_style)
        # Cold open: bright video and music at frame 0, first song inside 4 seconds.
        self.assertAlmostEqual(float(landscape_style["bookends"]["intro_duration"]), 3.8, places=2)
        self.assertEqual(float(landscape_style["bookends"]["video_fade_in"]), 0.0)
        self.assertAlmostEqual(float(landscape_style["bookends"]["audio_fade_in"]), 0.10, places=2)
        self.assertAlmostEqual(float(landscape_style["bookends"]["intro_slab_alpha_left"]), 0.78, places=2)
        self.assertAlmostEqual(float(landscape_style["bookends"]["intro_slab_alpha_right"]), 0.52, places=2)
        self.assertAlmostEqual(float(landscape_style["bookends"]["outro_duration"]), 15.0, places=2)
        self.assertEqual(
            landscape_style["bookends"]["outro_audio_cache_path"],
            "assets/clips/audio/rose_gone_inst.m4a",
        )
        self.assertFalse(bookends.is_bookends_enabled(shorts_style))
        self.assertFalse(bookends.is_bookends_enabled(landscape_style, override=False))


class KineticKSealAndIntroUnitTest(unittest.TestCase):
    def test_k_seal_counter_rotates_and_scales_cleanly(self):
        from render import bookends

        s1 = bookends.render_k_seal_frame(1.0, diameter=160, box_size=196)
        s2 = bookends.render_k_seal_frame(2.5, diameter=160, box_size=196)
        self.assertEqual(s1.mode, "RGBA")
        self.assertEqual(s1.size, (196, 196))
        self.assertGreater(np.count_nonzero(np.array(s1)[:, :, 3]), 1000)
        # Counter-rotating arcs must visibly move between t=1.0s and t=2.5s.
        diff = np.abs(np.array(s1, dtype=np.int16) - np.array(s2, dtype=np.int16)).mean()
        self.assertGreater(diff, 0.5)

    def test_intro_frames_form_hold_and_exit_to_zero_alpha(self):
        from render import bookends
        from render.thumbnail import resolve_chart_copy

        copy_obj = resolve_chart_copy(
            "kpop_new_week",
            [{"rank": str(i), "release_date": "2026.12.05"} for i in range(1, 36)],
            reference_date=date(2026, 12, 5),
        )
        self.assertEqual(copy_obj.date_label, "NOV 29 - DEC 5")

        layers = bookends.build_intro_layers(copy_obj, cw=1280, ch=720)
        f_start = bookends.render_intro_frame(layers, t=0.0, duration=6.0)
        f_mid = bookends.render_intro_frame(layers, t=3.0, duration=6.0)
        f_mid2 = bookends.render_intro_frame(layers, t=3.8, duration=6.0)
        f_exit = bookends.render_intro_frame(layers, t=5.75, duration=6.0)
        f_end = bookends.render_intro_frame(layers, t=6.0, duration=6.0)

        # Slab eases in from left: alpha at t=0 is far smaller than at hold t=3.0.
        a_start = np.array(f_start)[:, :, 3]
        a_mid = np.array(f_mid)[:, :, 3]
        a_exit = np.array(f_exit)[:, :, 3]
        a_end = np.array(f_end)[:, :, 3]

        self.assertLess(int(a_start.mean()), int(a_mid.mean()))
        # Hold keeps left slab visible and translucent while right MV area stays transparent.
        self.assertGreater(int(a_mid[:, :300].mean()), 150)
        self.assertEqual(int(a_mid[:, 640:].max()), 0)
        # Spinning Orbital K Seal keeps moving during hold.
        self.assertGreater(
            np.abs(np.array(f_mid, dtype=np.int16) - np.array(f_mid2, dtype=np.int16)).max(),
            10,
        )
        # During exit slab is sliding off left; at exact duration alpha is strictly 0.
        self.assertLess(int(a_exit.mean()), int(a_mid.mean()))
        self.assertEqual(int(a_end.max()), 0)

    def test_intro_slab_fades_horizontally_while_text_and_accents_stay_opaque(self):
        from render import bookends
        from render.thumbnail import resolve_chart_copy

        copy_obj = resolve_chart_copy(
            "kpop_new_week",
            [{"rank": str(i), "release_date": "2026.12.05"} for i in range(1, 36)],
            reference_date=date(2026, 12, 5),
        )
        cw, ch = 1280, 720
        layers = bookends.build_intro_layers(copy_obj, cw=cw, ch=ch)
        f_mid = bookends.render_intro_frame(layers, t=3.0, duration=6.0)
        arr = np.array(f_mid)
        alpha = arr[:, :, 3]

        # Open plum fill near bottom-left is ~78% opaque and tapers toward ~52% near diagonal edge.
        row_y = int(round(0.93 * ch))
        left_fill_a = float(np.median(alpha[row_y - 4:row_y + 4, 30:70]))
        right_fill_a = float(np.median(alpha[row_y - 4:row_y + 4, 410:450]))
        self.assertGreater(left_fill_a, 180.0)
        self.assertLess(left_fill_a, 215.0)
        self.assertGreater(right_fill_a, 125.0)
        self.assertLess(right_fill_a, 165.0)
        self.assertGreater(left_fill_a - right_fill_a, 35.0)

        # Rose left spine, gold diagonal edge, rose date strip, K seal, and title ink stay opaque.
        self.assertEqual(int(alpha[ch // 2, 2]), 255)
        edge_x = int(round(bookends._intro_slab_edge_x(ch / 2.0, cw, ch)))
        self.assertEqual(int(alpha[ch // 2, edge_x]), 255)
        date_y = int(round(0.715 * ch))
        date_x = int(round(0.06 * cw))
        self.assertEqual(int(alpha[date_y, date_x]), 255)
        self.assertEqual(int(alpha[layers["seal_cy"], layers["seal_cx"]]), 255)
        title_alpha = np.array(layers["title_layers"][0])[:, :, 3]
        slab_w = title_alpha.shape[1]
        self.assertEqual(int(title_alpha.max()), 255)
        self.assertEqual(int(alpha[:, :slab_w][title_alpha == 255].min()), 255)

        # Config clamps explicit overrides into [0.0, 1.0].
        clamped = bookends.get_bookends_config(
            {"bookends": {"intro_slab_alpha_left": 1.4, "intro_slab_alpha_right": -0.2}}
        )
        self.assertEqual(clamped["intro_slab_alpha_left"], 1.0)
        self.assertEqual(clamped["intro_slab_alpha_right"], 0.0)

    def test_k_total_wordmark_palette_and_old_channel_name(self):
        from render import bookends
        from render.thumbnail import ThumbnailCopy

        self.assertEqual(bookends.get_bookends_config({})["channel_name"], "K-TOTAL")
        old = bookends.get_bookends_config({"bookends": {"channel_name": "K-POP SONGS RANKINGS"}})
        self.assertEqual(old["channel_name"], "K-TOTAL")
        custom = bookends.get_bookends_config({"bookends": {"channel_name": "MY CHARTS"}})
        self.assertEqual(custom["channel_name"], "MY CHARTS")

        def count(arr, rgb, tol=6):
            sel = arr[:, :, 3] == 255
            for i, v in enumerate(rgb):
                sel &= np.abs(arr[:, :, i].astype(np.int16) - v) <= tol
            return int(sel.sum())

        rose, paper, gold = (255, 46, 122), (244, 241, 234), (255, 199, 46)

        copy_obj = ThumbnailCopy(
            kicker="WEEKLY CHART",
            title_lines=("TOP 10", "K-POP SONGS", "EVERY YEAR"),
            date_label="NOV 29 - DEC 5",
            subtitle="35 OFFICIAL RELEASES",
        )
        layers = bookends.build_intro_layers(copy_obj, cw=1920, ch=1080)
        header = np.array(layers["header_layer"])
        ch_y0 = int(round(0.168 * 1080)) - 2
        mark = header[ch_y0:ch_y0 + 40]
        # Warm Paper letters with a Seoul Rose hyphen between them.
        self.assertGreater(count(mark, paper), 150)
        self.assertGreater(count(mark, rose), 15)
        rose_xs = np.where(np.all(np.abs(mark[:, :, :3].astype(np.int16) - rose) <= 6, axis=2) & (mark[:, :, 3] == 255))[1]
        paper_xs = np.where(np.all(np.abs(mark[:, :, :3].astype(np.int16) - paper) <= 6, axis=2) & (mark[:, :, 3] == 255))[1]
        self.assertLess(paper_xs.min(), rose_xs.min())
        self.assertGreater(paper_xs.max(), rose_xs.max())
        # A TOP N title line is Signal Gold; other lines are Warm Paper.
        for line, tl in zip(copy_obj.title_lines, layers["title_layers"]):
            arr = np.array(tl)
            want, other = (gold, paper) if line.upper().startswith("TOP ") else (paper, gold)
            self.assertGreater(count(arr, want), 500, line)
            self.assertEqual(count(arr, other, tol=3), 0, line)

        outro = bookends.build_outro_layers(cw=1920, ch=1080)
        bg = np.array(outro["bg"])
        self.assertEqual(tuple(int(v) for v in bg[540, 4]), (*rose, 255))
        self.assertEqual(tuple(int(v) for v in bg[5, 960][:3]), (12, 10, 18))
        hdr = bg[int(round(0.088 * 1080)) - 2:int(round(0.088 * 1080)) + 34, :960]
        self.assertGreater(count(hdr, paper), 150)
        self.assertGreater(count(hdr, rose), 15)

    def test_k_total_wordmark_rose_stays_on_the_hyphen(self):
        from render import bookends
        from PIL import ImageDraw

        font_path = bookends.display_font_path("K-TOTAL")
        # Intro and outro wordmark sizes at 720p, 1080p and 1440p.
        for size in (15, 19, 28, 29, 37, 42, 56):
            with self.subTest(size=size):
                font = bookends._load_font(size, font_path)
                img = Image.new("RGBA", (400, 120), (0, 0, 0, 0))
                x0, y0 = 20, 30
                bookends._draw_wordmark(img, x0, y0, "K-TOTAL", font, shadow_fill=(0, 0, 0, 0))
                arr = np.array(img)
                # The hyphen drawn alone at its place in the full-word layout.
                d = ImageDraw.Draw(img)
                bx0, by0, _, _ = bookends._measured_ink_box(d, font, "K-TOTAL")
                dx, dy = x0 - bx0, y0 - by0
                origin = dx + font.getlength("K-") - font.getlength("-")
                hy = Image.new("L", img.size, 0)
                overlay._draw_at_origin(ImageDraw.Draw(hy), origin, dy, "-", font, 255)
                hx0, hy0, hx1, hy1 = hy.getbbox()
                # Rose ink (green far below Warm Paper's 241) only inside the hyphen's own box.
                rose_like = (arr[:, :, 3] > 0) & (arr[:, :, 1] < 200)
                ys, xs = np.nonzero(rose_like)
                self.assertGreater(len(xs), 0)
                self.assertGreaterEqual(int(xs.min()), hx0)
                self.assertLess(int(xs.max()), hx1)
                self.assertGreaterEqual(int(ys.min()), hy0)
                self.assertLess(int(ys.max()), hy1)
                # The K and TOTAL letters carry no rose at all.
                k_box = Image.new("L", img.size, 0)
                overlay._draw_at_origin(ImageDraw.Draw(k_box), dx, dy, "K", font, 255)
                k_mask = np.array(k_box) > 0
                self.assertEqual(int((rose_like & k_mask).sum()), 0)
                opaque = arr[:, :, 3] == 255
                self.assertGreater(int((opaque & k_mask).sum()), 0)
                self.assertTrue(np.all(arr[opaque & k_mask][:, :3] == (244, 241, 234)))

    def test_intro_wordmark_cap_height_and_clearance(self):
        from render import bookends
        from render.thumbnail import ThumbnailCopy

        variants = (
            ("ALL-TIME K-POP", ("MOST VIEWED", "K-POP SONGS", "TOP 100")),
            ("WEEKLY CHART", ("TOP 10", "K-POP SONGS", "EVERY YEAR")),
            ("ALL-TIME K-POP GIRL GROUPS AND SOLOISTS", ("MOST VIEWED GIRL GROUP SONGS", "TOP 100 OF ALL TIME EVER", "BLACKPINK TWICE ITZY")),
        )
        for ch in (720, 1080, 1440):
            cw = ch * 16 // 9
            s = ch / 1080.0
            for kicker, lines in variants:
                with self.subTest(ch=ch, kicker=kicker):
                    copy_obj = ThumbnailCopy(kicker=kicker, title_lines=lines, date_label="DECEMBER 2026", subtitle="100 SONGS")
                    layers = bookends.build_intro_layers(copy_obj, cw=cw, ch=ch)
                    header = np.array(layers["header_layer"])
                    rule_y1 = int(round(0.146 * ch)) + max(3, int(round(5 * s)))
                    # Warm Paper and Seoul Rose wordmark ink below the rose rule.
                    band = header[rule_y1:]
                    paper = (band[:, :, 3] == 255) & (np.abs(band[:, :, :3].astype(np.int16) - (244, 241, 234)).max(axis=2) <= 6)
                    rows = np.nonzero(paper.any(axis=1))[0]
                    top, bottom = rule_y1 + int(rows.min()), rule_y1 + int(rows.max()) + 1
                    self.assertGreaterEqual(top - rule_y1, int(round(12 * s)))
                    if ch == 1080:
                        self.assertGreaterEqual(bottom - top, 26)
                    # Not smaller than the kicker above the rule.
                    kick = header[:int(round(0.146 * ch))]
                    k_rows = np.nonzero((kick[:, :, 3] == 255).any(axis=1))[0]
                    self.assertGreaterEqual(bottom - top, int(k_rows.max()) - int(k_rows.min()) - int(round(6 * s)))
                    # Clear of the first title line.
                    t_rows = np.nonzero((np.array(layers["title_layers"][0])[:, :, 3] > 0).any(axis=1))[0]
                    self.assertLess(bottom + int(round(40 * s)), int(t_rows.min()))

    @unittest.skipUnless(_HAS_FFMPEG, "ffmpeg required")
    def test_snap_intro_to_beat_drop_finds_energy_jump(self):
        from render import bookends

        with tempfile.TemporaryDirectory() as tmp:
            clip = _make_rich_test_mp4(
                Path(tmp) / "prechorus_drop.mp4",
                duration=12.0,
                width=320,
                height=180,
                drop_at=5.70,
            )
            snapped = bookends.snap_intro_to_beat_drop(
                str(clip), target_pre_roll=6.0, window_s=0.45, fps=30,
            )
            self.assertAlmostEqual(snapped, 5.70, delta=0.14)


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg required for outro and E2E bookends tests")
class OutroRendererTest(unittest.TestCase):
    def test_outro_scales_to_1080p_and_1440p_with_safe_bottom_zone(self):
        from render import bookends

        for cw, ch in ((1920, 1080), (2560, 1440)):
            with self.subTest(size=f"{cw}x{ch}"):
                layers = bookends.build_outro_layers(cw=cw, ch=ch)
                frame = bookends.render_outro_frame(layers, t=7.5, duration=15.0)
                self.assertEqual(frame.size, (cw, ch))
                self.assertEqual(frame.mode, "RGB")

                # Two symmetric 16:9 card frames exist in layout metadata.
                left_card = layers["left_card"]
                right_card = layers["right_card"]
                lw = left_card[2] - left_card[0]
                lh = left_card[3] - left_card[1]
                rw = right_card[2] - right_card[0]
                rh = right_card[3] - right_card[1]
                self.assertAlmostEqual(lw / lh, 16.0 / 9.0, delta=0.05)
                self.assertAlmostEqual(rw / rh, 16.0 / 9.0, delta=0.05)
                self.assertEqual(lw, rw)
                self.assertEqual(lh, rh)

                # Subscribe seal + label + bottom rail stay strictly above YouTube bottom 10% player controls.
                self.assertLess(layers["bottom_rail_y"], int(round(ch * 0.90)))
                self.assertLess(layers["subscribe_label_bottom"], layers["bottom_rail_y"])

                # Final frame fades cleanly to black.
                end_frame = bookends.render_outro_frame(layers, t=15.0, duration=15.0)
                self.assertLess(float(np.array(end_frame).mean()), 3.0)

    def test_render_outro_clip_offline_fallback_and_cached_audio_and_hw_fallback(self):
        from render import bookends

        style = copy.deepcopy(overlay.load_style(config.TEMPLATES_DIR / "style.json"))
        style["canvas"] = {"width": 640, "height": 360, "fps": 15}
        style["bookends"]["outro_duration"] = 4.0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            style["bookends"]["outro_audio_cache_path"] = str(root / "missing_cache.m4a")
            out_offline = root / "outro_offline.mp4"

            with mock.patch("shared.ytdlp_throttle.run_with_fallback", side_effect=AssertionError("offline must not hit network")):
                rendered = bookends.render_outro_clip(
                    style, out_offline, duration=4.0, offline=True,
                )

            self.assertEqual(rendered, out_offline)
            self.assertTrue(out_offline.is_file())
            info = _probe_video_info(out_offline)
            self.assertAlmostEqual(float(info["format"]["duration"]), 4.0, delta=0.25)
            audio_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
            self.assertEqual(len(audio_streams), 1)
            self.assertEqual(int(audio_streams[0]["sample_rate"]), 48000)
            self.assertEqual(int(audio_streams[0]["channels"]), 2)
            # Audio has signal in body and fades smoothly toward silence at the end.
            rms_mid = _extract_audio_rms_window(out_offline, 1.0, 1.0)
            rms_end = _extract_audio_rms_window(out_offline, 3.6, 0.35)
            self.assertGreater(rms_mid, 0.02)
            self.assertLess(rms_end, rms_mid * 0.45)

            # Cached audio mix path works without hitting network.
            cached_audio = root / "rose_gone_inst.m4a"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "sine=frequency=523.25:sample_rate=48000:duration=10",
                    "-c:a", "aac", "-ac", "2", "-ar", "48000", "-b:a", "128k",
                    str(cached_audio),
                ],
                check=True,
            )
            style["bookends"]["outro_audio_cache_path"] = str(cached_audio)
            out_cached = root / "outro_cached.mp4"
            with mock.patch("shared.ytdlp_throttle.run_with_fallback", side_effect=AssertionError("cached audio must not re-download")):
                bookends.render_outro_clip(style, out_cached, duration=4.0, offline=True)
            self.assertTrue(out_cached.is_file())
            self.assertGreater(_extract_audio_rms_window(out_cached, 0.8, 1.0), 0.02)

            # HW encoder failure falls back cleanly to CPU libx264 with atomic staging.
            out_hw_fallback = root / "outro_hw.mp4"
            real_popen = subprocess.Popen
            call_count = {"n": 0}

            def _flaky_popen(cmd, *args, **kwargs):
                call_count["n"] += 1
                if call_count["n"] == 1 and "h264_nvenc" in cmd:
                    fake_proc = mock.MagicMock()
                    fake_proc.stdin.write.side_effect = BrokenPipeError("nvenc unavailable")
                    fake_proc.stdin.close.side_effect = BrokenPipeError("broken")
                    fake_proc.stderr.read.return_value = b"Cannot load libcuda.so"
                    fake_proc.stderr.closed = False
                    fake_proc.wait.return_value = 1
                    fake_proc.poll.return_value = 1
                    return fake_proc
                return real_popen(cmd, *args, **kwargs)

            with mock.patch("render.bookends.subprocess.Popen", side_effect=_flaky_popen):
                bookends.render_outro_clip(
                    style, out_hw_fallback, duration=3.0, codec="h264_nvenc", offline=True,
                )
            self.assertGreaterEqual(call_count["n"], 2)
            self.assertTrue(out_hw_fallback.is_file())
            self.assertGreater(out_hw_fallback.stat().st_size, 1000)
            # No temp staging files left behind.
            leftovers = [p.name for p in root.iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])


class CacheCleanupBookendsTest(unittest.TestCase):
    def test_preserves_rose_gone_audio_cache_and_cleans_bookends_intermediates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips_dir = root / "clips"
            raw_dir = clips_dir / "raw"
            audio_dir = clips_dir / "audio"
            run_dir = clips_dir / "kpop_new_week"
            data_dir = root / "data"
            charts_dir = data_dir / "charts"
            for d in (raw_dir, audio_dir, run_dir, charts_dir):
                d.mkdir(parents=True)

            audio_file = audio_dir / "rose_gone_inst.m4a"
            audio_meta = audio_dir / "rose_gone_inst.m4a.meta.json"
            audio_file.write_bytes(b"audio-bytes")
            audio_meta.write_text('{"audio_url": "https://www.youtube.com/watch?v=Ri8WF0yGjp8"}', encoding="utf-8")

            intro_raw = run_dir / "intro_raw_rank2.mp4"
            outro_mp4 = run_dir / "outro.mp4"
            seg_outro = run_dir / "seg_outro.mp4"
            trans_outro = run_dir / "trans_outro.mp4"
            final_mp4 = run_dir / "final_compilation.mp4"
            render_meta = run_dir / "render_meta.json"
            for f in (intro_raw, outro_mp4, seg_outro, trans_outro, final_mp4):
                f.write_bytes(b"video")
            render_meta.write_text('{"intro_duration": 6.0}', encoding="utf-8")

            plan = cache_cleanup.plan_cleanup(
                clips_dir=clips_dir,
                raw_cache_dir=raw_dir,
                data_dir=data_dir,
                charts_dir=charts_dir,
                songs_csv=data_dir / "songs.csv",
                temp_dirs=[],
                staging_grace_seconds=0.0,
            )
            planned_paths = {item.path for item in plan.deletion_items}
            self.assertNotIn(audio_file, planned_paths)
            self.assertNotIn(audio_meta, planned_paths)
            self.assertNotIn(final_mp4, planned_paths)
            self.assertNotIn(render_meta, planned_paths)
            self.assertIn(intro_raw, planned_paths)
            self.assertIn(outro_mp4, planned_paths)
            self.assertIn(seg_outro, planned_paths)
            self.assertIn(trans_outro, planned_paths)


class ChapterOffsetTest(unittest.TestCase):
    def test_chapters_reflect_pre_roll_from_explicit_or_render_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "kpop_new_week.csv"
            csv_path.write_text(
                "rank,title,artist,url,start,end\n"
                "1,Song One,Artist A,https://youtu.be/aaaaaaaaaaa,30.00,45.00\n"
                "2,Song Two,Artist B,https://youtu.be/bbbbbbbbbbb,40.00,55.00\n",
                encoding="utf-8",
            )
            video_path = root / "final_compilation.mp4"
            video_path.write_bytes(b"0" * 512)
            (root / "render_meta.json").write_text(
                json.dumps({"intro_duration": 6.0, "outro_duration": 15.0, "bookends_enabled": True}),
                encoding="utf-8",
            )

            lines = youtube_upload.build_tracklist_lines(
                csv_path, ranked=True, clip_duration=15.0, overlap=0.6, video_path=video_path,
            )
            # Song #2 starts at 0:00 and runs 15.0 + 6.0 - 0.6 = 20.4s -> Song #1 starts at 0:20!
            self.assertEqual(lines[0][0], "0:00 2. Artist B - Song Two")
            self.assertEqual(lines[1][0], "0:20 1. Artist A - Song One")

            # Explicit intro_duration overrides sidecar.
            lines_no_intro = youtube_upload.build_tracklist_lines(
                csv_path, ranked=True, clip_duration=15.0, overlap=0.6,
                video_path=video_path, intro_duration=0.0,
            )
            self.assertEqual(lines_no_intro[1][0], "0:14 1. Artist A - Song One")


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg required for full 2-song landscape E2E compilation")
class LandscapeBookendsE2ETest(unittest.TestCase):
    def test_two_song_landscape_compilation_with_intro_outro_and_chapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            clips_dir = root / "clips"
            raw_dir.mkdir()
            clips_dir.mkdir()

            vid1 = "e2esong0001"
            vid2 = "e2esong0002"
            raw1 = _make_rich_test_mp4(
                raw_dir / f"{vid1}_360p.mp4",
                duration=15.0, width=640, height=360, fps=15, color="0x336699", freq=440.0,
            )
            raw2 = _make_rich_test_mp4(
                raw_dir / f"{vid2}_360p.mp4",
                duration=15.0, width=640, height=360, fps=15, color="0x994433", freq=554.37,
            )
            # Pre-built extended 21s clip for Song #0 (rank 2 in reverse countdown) with beat drop at 3.60s.
            ext_source = _make_rich_test_mp4(
                root / "ext_song2.mp4",
                duration=21.0, width=640, height=360, fps=15, color="0x2e6b4f", freq=523.25, drop_at=3.60,
            )

            raw1_bytes_before = raw1.read_bytes()
            raw2_bytes_before = raw2.read_bytes()

            with mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)):
                encoding.write_raw_window(str(raw1), "30.00", "45.00")
                encoding.write_raw_window(str(raw2), "40.00", "55.00")

            csv_path = root / "kpop_new_week.csv"
            fieldnames = [
                "rank", "title", "artist", "url", "peak", "is_new_entry",
                "start", "end", "years_on_chart", "release_date",
                "last_views", "last_rank", "views_baseline", "views_baseline_at",
            ]
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerow({
                    "rank": "1", "title": "Hero Chorus", "artist": "Star Group",
                    "url": f"https://www.youtube.com/watch?v={vid1}",
                    "peak": "1", "is_new_entry": "false",
                    "start": "30.00", "end": "45.00",
                    "years_on_chart": "1", "release_date": "2026.12.05",
                    "last_views": "500000", "last_rank": "1",
                    "views_baseline": "", "views_baseline_at": "",
                })
                w.writerow({
                    "rank": "2", "title": "Opening Track", "artist": "Debut Unit",
                    "url": f"https://www.youtube.com/watch?v={vid2}",
                    "peak": "2", "is_new_entry": "false",
                    "start": "40.00", "end": "55.00",
                    "years_on_chart": "1", "release_date": "2026.12.04",
                    "last_views": "250000", "last_rank": "2",
                    "views_baseline": "", "views_baseline_at": "",
                })

            style = copy.deepcopy(overlay.load_style(config.TEMPLATES_DIR / "style.json"))
            style["canvas"] = {"width": 640, "height": 360, "fps": 15}
            style["bar"]["solid_height"] = 64
            style["bar"]["fade_height"] = 8
            style["bar"]["bottom_margin"] = 24
            style["bar"]["margin_left"] = 36
            style["bar"]["margin_right"] = 36
            style["rank"]["fontsize"] = 26
            style["rank_change"]["fontsize"] = 14
            style["title"]["fontsize"] = 22
            style["title"]["artist_fontsize"] = 15
            style["stats"]["fontsize"] = 14
            style["badge"]["diameter"] = 80
            cached_outro_audio = root / "rose_gone_inst.m4a"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "sine=frequency=329.63:sample_rate=48000:duration=20",
                    "-c:a", "aac", "-ac", "2", "-ar", "48000", "-b:a", "128k",
                    str(cached_outro_audio),
                ],
                check=True,
            )
            (root / "rose_gone_inst.m4a.meta.json").write_text(
                json.dumps({
                    "audio_url": style["bookends"]["outro_audio_url"],
                    "audio_start": 0.0,
                }),
                encoding="utf-8",
            )
            style["bookends"]["outro_audio_cache_path"] = str(cached_outro_audio)

            def _fake_download_extended(rank, url, start, end, out_path, min_height=None):
                shutil.copy2(ext_source, out_path)
                return str(out_path)

            fake_meta = {
                f"https://www.youtube.com/watch?v={vid1}": {
                    "views": 500000, "release_date": "2026.12.05", "release_year": "2026",
                },
                f"https://www.youtube.com/watch?v={vid2}": {
                    "views": 250000, "release_date": "2026.12.04", "release_year": "2026",
                },
            }

            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)))
                stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)))
                stack.enter_context(
                    mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: fake_meta, lambda *a, **k: []))
                )
                stack.enter_context(mock.patch.object(pipeline, "load_style", return_value=style))
                stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
                stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
                stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
                stack.enter_context(mock.patch.object(encoding, "download_extended_clip", side_effect=_fake_download_extended))
                stack.enter_context(mock.patch("shared.ytdlp_throttle.run_with_fallback", side_effect=AssertionError("no network in E2E test")))
                with contextlib.redirect_stdout(io.StringIO()):
                    pipeline.run_pipeline(
                        csv_file=str(csv_path),
                        offline=False,
                        download_workers=1,
                        encode_workers=1,
                    )

            run_dir = clips_dir / "kpop_new_week"
            final_mp4 = run_dir / "final_compilation.mp4"
            meta_json = run_dir / "render_meta.json"
            self.assertTrue(final_mp4.is_file())
            self.assertTrue(meta_json.is_file())

            # Exact duration: ~18.6s (Song 0 w/ pre-roll) + ~14.4s (Song 1) + ~14.0s (Outro) = ~47.2s.
            info = _probe_video_info(final_mp4)
            total_dur = float(info["format"]["duration"])
            self.assertAlmostEqual(total_dur, 47.2, delta=0.8)

            # Cold open: frame 0 is already bright picture, not black.
            open_frame = np.array(_extract_frame_rgb(final_mp4, 0.0))
            self.assertGreater(open_frame[60:140, 420:580].mean(), 40.0)

            # Verify lower-third bar sweeps in visibly right after the beat drop (not dropped by FFmpeg 6.1).
            meta_obj = json.loads(meta_json.read_text(encoding="utf-8"))
            pre_roll_actual = float(meta_obj["intro_overlay_duration"])
            sweep_frame = np.array(_extract_frame_rgb(final_mp4, pre_roll_actual + 0.35))
            # Left bar region (y=275..325, x=15..120) must be darkened by the sweeping bar vs bg (color 0x2e6b4f ~ mean 80).
            bar_luma = sweep_frame[275:325, 15:120].mean()
            bg_luma = sweep_frame[60:140, 420:580].mean()
            self.assertLess(bar_luma, bg_luma * 0.55)

            # Music at full level right after a 0.10s click guard, smooth fade-out at end.
            rms_open = _extract_audio_rms_window(final_mp4, 0.10, 0.25)
            rms_pre = _extract_audio_rms_window(final_mp4, 2.0, 1.0)
            rms_chorus = _extract_audio_rms_window(final_mp4, 7.0, 1.5)
            rms_outro_body = _extract_audio_rms_window(final_mp4, total_dur - 10.0, 2.0)
            rms_outro_end = _extract_audio_rms_window(final_mp4, total_dur - 0.35, 0.30)
            self.assertGreater(rms_open, rms_pre * 0.75)
            self.assertGreater(rms_chorus, rms_pre)
            self.assertGreater(rms_outro_body, 0.015)
            self.assertLess(rms_outro_end, rms_outro_body * 0.35)

            # Shared raw cache clips were NEVER mutated.
            self.assertEqual(raw1.read_bytes(), raw1_bytes_before)
            self.assertEqual(raw2.read_bytes(), raw2_bytes_before)

            # Intermediates (intro_raw, outro, seg_*, trans_*) were cleaned up automatically.
            remaining_mp4s = sorted(p.name for p in run_dir.glob("*.mp4"))
            self.assertEqual(remaining_mp4s, ["final_compilation.mp4"])

            # Chapters reflect real snapped pre-roll (~3.6s -> Song #1 starts at 0:18).
            lines = youtube_upload.build_tracklist_lines(
                csv_path, ranked=True, clip_duration=15.0, overlap=0.6, video_path=final_mp4,
            )
            self.assertEqual(lines[0][0], "0:00 2. Debut Unit - Opening Track")
            self.assertEqual(lines[1][0], "0:18 1. Star Group - Hero Chorus")

            # A copy with no render_meta.json beside it reads the same timing from its MP4 tag.
            with tempfile.TemporaryDirectory() as copy_tmp:
                copied = Path(copy_tmp) / "kpop_new_week-20261205.mp4"
                shutil.copyfile(final_mp4, copied)
                copy_lines = youtube_upload.build_tracklist_lines(
                    csv_path, ranked=True, clip_duration=15.0, overlap=0.6, video_path=copied,
                )
            self.assertEqual(copy_lines, lines)

            # Clip usage records only real song video IDs (never intro_raw_* or outro).
            usage = encoding.read_clip_usage(raw_dir)
            self.assertEqual(set(usage.keys()), {vid1, vid2})

    def test_offline_lead_in_failure_falls_back_to_cached_clip_and_bookends_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            clips_dir = root / "clips"
            raw_dir.mkdir()
            clips_dir.mkdir()

            vid1 = "offsong0001"
            raw1 = _make_rich_test_mp4(
                raw_dir / f"{vid1}_360p.mp4",
                duration=15.0, width=640, height=360, fps=15, color="0x446688", freq=440.0,
            )
            with mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)):
                encoding.write_raw_window(str(raw1), "30.00", "45.00")

            csv_path = root / "offline_chart.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "rank", "title", "artist", "url", "peak", "is_new_entry",
                    "start", "end", "years_on_chart", "release_date",
                    "last_views", "last_rank", "views_baseline", "views_baseline_at",
                ])
                w.writeheader()
                w.writerow({
                    "rank": "1", "title": "Solo Track", "artist": "Artist Solo",
                    "url": f"https://www.youtube.com/watch?v={vid1}",
                    "peak": "1", "is_new_entry": "false",
                    "start": "30.00", "end": "45.00",
                    "years_on_chart": "1", "release_date": "2026.12.05",
                    "last_views": "300000", "last_rank": "1",
                    "views_baseline": "", "views_baseline_at": "",
                })

            style = copy.deepcopy(overlay.load_style(config.TEMPLATES_DIR / "style.json"))
            style["canvas"] = {"width": 640, "height": 360, "fps": 15}
            style["bar"]["solid_height"] = 64
            style["bar"]["fade_height"] = 8
            style["bar"]["bottom_margin"] = 24
            style["bar"]["margin_left"] = 36
            style["bar"]["margin_right"] = 36
            style["rank"]["fontsize"] = 26
            style["rank_change"]["fontsize"] = 14
            style["title"]["fontsize"] = 22
            style["title"]["artist_fontsize"] = 15
            style["stats"]["fontsize"] = 14
            style["bookends"]["outro_duration"] = 5.0
            style["bookends"]["outro_audio_cache_path"] = str(root / "missing_offline_audio.m4a")

            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)))
                stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)))
                stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
                stack.enter_context(mock.patch.object(pipeline, "load_style", return_value=style))
                stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
                stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
                stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
                extended = stack.enter_context(mock.patch.object(
                    encoding, "download_extended_clip", side_effect=RuntimeError("EXTENDED DOWNLOAD failed"),
                ))
                stack.enter_context(mock.patch("shared.ytdlp_throttle.run_with_fallback", side_effect=AssertionError("offline must not hit network")))
                with contextlib.redirect_stdout(io.StringIO()):
                    pipeline.run_pipeline(
                        csv_file=str(csv_path),
                        offline=True,
                        download_workers=1,
                        encode_workers=1,
                    )
            # Offline keeps the saved CSV values but still asks for the lead-in.
            self.assertEqual(extended.call_count, 1)

            run_dir = clips_dir / "offline_chart"
            final_mp4 = run_dir / "final_compilation.mp4"
            self.assertTrue(final_mp4.is_file())
            # 15s cached clip + 5s outro - 1s crossfade = ~19.0s.
            dur = float(_probe_video_info(final_mp4)["format"]["duration"])
            self.assertAlmostEqual(dur, 19.0, delta=0.6)
            meta = json.loads((run_dir / "render_meta.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["bookends_enabled"])
            # The lead-in download failed, so the cached 15s clip is not extended and the chapter offset stays 0.0.
            self.assertEqual(meta["intro_duration"], 0.0)
            self.assertGreater(meta["intro_overlay_duration"], 3.0)

            # Opt-out via bookends=False renders plain 15s video and resets render_meta.json.
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(encoding, "RAW_CACHE_DIR", str(raw_dir)))
                stack.enter_context(mock.patch.object(pipeline, "CLIPS_DIR", str(clips_dir)))
                stack.enter_context(mock.patch.object(pipeline, "_select_backend", return_value=(lambda urls: {}, lambda *a, **k: [])))
                stack.enter_context(mock.patch.object(pipeline, "load_style", return_value=style))
                stack.enter_context(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
                stack.enter_context(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda r, u, s, e, p, **kw: p))
                stack.enter_context(mock.patch.object(pipeline, "_clip_failure_reason", return_value=None))
                with contextlib.redirect_stdout(io.StringIO()):
                    pipeline.run_pipeline(
                        csv_file=str(csv_path),
                        offline=True,
                        download_workers=1,
                        encode_workers=1,
                        bookends=False,
                    )
            dur_no_bookends = float(_probe_video_info(final_mp4)["format"]["duration"])
            self.assertAlmostEqual(dur_no_bookends, 15.0, delta=0.5)
            meta_after = json.loads((run_dir / "render_meta.json").read_text(encoding="utf-8"))
            self.assertFalse(meta_after["bookends_enabled"])
            self.assertEqual(meta_after["intro_duration"], 0.0)

    def test_badged_first_song_shows_badge_immediately_after_bar_entrance(self):
        from render import bookends
        from render.thumbnail import resolve_chart_copy

        style = copy.deepcopy(overlay.load_style(config.TEMPLATES_DIR / "style.json"))
        cw, ch, fps = 640, 360, 15
        style["canvas"] = {"width": cw, "height": ch, "fps": fps}
        style["bar"]["solid_height"] = 64
        style["bar"]["fade_height"] = 8
        style["bar"]["bottom_margin"] = 24
        style["bar"]["margin_left"] = 36
        style["bar"]["margin_right"] = 36
        style["rank"]["fontsize"] = 26
        style["rank_change"]["fontsize"] = 14
        style["title"]["fontsize"] = 22
        style["title"]["artist_fontsize"] = 15
        style["stats"]["fontsize"] = 14
        style["badge"]["diameter"] = 84
        style["badge"]["margin_right"] = 28
        style["badge"]["fontsize"] = 14
        style["badge"]["min_fontsize"] = 10
        style["badge"]["kicker_fontsize"] = 10
        style["badge"]["kicker_min_fontsize"] = 8

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = _make_rich_test_mp4(
                root / "badged_intro_song.mp4",
                duration=21.0, width=cw, height=ch, fps=fps, color="0x122238", freq=440.0,
            )
            copy_obj = resolve_chart_copy(
                "kpop_alltime",
                [{"rank": "1", "release_date": "2026.12.05"}],
                reference_date=date(2026, 12, 5),
            )
            intro_mov, intro_frames = bookends.render_intro_animation(
                copy_obj, root / "intro.mov", cw=cw, ch=ch, fps=fps, duration=6.0,
                font_path=style["font_bold"],
            )
            seg_path = encoding.encode_song(
                style, str(raw),
                rank=1, title="Chart Climber", artist="Rising Star",
                peak=1, entry_type="highest_increase", views=9_500_000,
                release_date="2026.12.05", months_on_chart=3,
                views_gained=2_000_000, rank_change="↑5",
                codec=None, head_trim=0.0, tail_trim=0.0,
                clips_dir=str(root), ranked=True, max_duration=21.0,
                intro_mov=str(intro_mov), intro_frames=intro_frames,
                video_fade_in_duration=0.50,
            )

            box, bx, by = overlay.badge_geometry(style)
            cx = bx + box // 2
            cy = by + box // 2
            r = 18

            def _orange_signal(ts: float) -> float:
                frame = np.array(_extract_frame_rgb(seg_path, ts), dtype=np.float64)
                patch = frame[cy - r : cy + r, cx - r : cx + r]
                # highest_increase badge core is orange [238, 117, 16] vs dark blue bg [18, 34, 56].
                return float((patch[:, :, 0] - patch[:, :, 2]).mean())

            # Hidden during the cold-open intro.
            self.assertLess(_orange_signal(3.0), 10.0)
            # Visible immediately after bar entrance (6.0s intro + 1.35s bar entrance -> 7.8s).
            self.assertGreater(_orange_signal(7.8), 60.0)
            # Still visible during later hold and cleanly gone in the trailing bare window.
            self.assertGreater(_orange_signal(14.5), 60.0)
            self.assertLess(_orange_signal(20.6), 10.0)


if __name__ == "__main__":
    unittest.main()
