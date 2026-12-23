"""Tests for the 9:16 Shorts cold-open intro: timing, title layout, and Clip 1 lead-in."""

import contextlib
import csv
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import ImageChops

from tests.test_song_section import _tone_segment, _write_mp4_from_samples

import run
from render import encoding, overlay, pipeline, shorts_intro
from shared import config, render_meta


_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
FPS = 30
CW, CH = 1080, 1920


def _hero(t):
    return shorts_intro.text_state(t, (shorts_intro.HERO_SETTLE, shorts_intro.HERO_LIFT))


def _top(t):
    return shorts_intro.text_state(t, (shorts_intro.TOP_SETTLE, shorts_intro.TOP_LIFT))


class IntroTimingTest(unittest.TestCase):
    # Frame: (hero alpha, blur weight, header alpha) at sampled points of the intro timeline.
    TIMELINE_SAMPLES = {
        36: (1.0, 1.0, 0.0),
        66: (0.5, 0.800, 0.0),
        68: (0.2653, 0.6625, 0.0),
        72: (0.0394, 0.2986, 0.0),
        73: (0.0185, None, 0.2062),
        74: (0.0067, None, 0.3819),
        75: (0.0015, None, 0.5295),
        76: (0.0001, None, 0.6515),
        77: (0.0, 0.059, 0.7504),
        80: (0.0, 0.0111, 0.9324),
        84: (0.0, 0.0, None),
        86: (0.0, 0.0, 1.0),
    }

    def test_curves_match_intro_timeline(self):
        for frame, (text, blur, header) in self.TIMELINE_SAMPLES.items():
            t = frame / FPS
            with self.subTest(frame=frame):
                self.assertAlmostEqual(_hero(t)[0], text, delta=5e-4)
                self.assertAlmostEqual(_top(t)[0], text, delta=5e-4)
                if blur is not None:
                    self.assertAlmostEqual(shorts_intro.blur_weight(t), blur, delta=5e-4)
                if header is not None:
                    self.assertAlmostEqual(shorts_intro.header_alpha(t), header, delta=5e-4)
                self.assertEqual(shorts_intro.black_alpha(t), 0.0)

    def test_fade_in_settle_and_stationary_hold(self):
        self.assertEqual(shorts_intro.black_alpha(0.0), 1.0)
        self.assertEqual(shorts_intro.black_alpha(6 / FPS), 0.0)
        # Frame 6 (0.20 s): gold has settled, the hero is crisp and almost settled.
        self.assertAlmostEqual(_top(6 / FPS)[0], 0.999, delta=5e-4)
        self.assertGreater(_hero(6 / FPS)[0], 0.98)
        alpha, scale, dy = _hero(1 / FPS)
        self.assertLess(alpha, 0.5)
        self.assertLess(scale, 1.0)
        self.assertGreater(dy, 0.0)
        for frame in range(8, 56):
            t = frame / FPS
            self.assertEqual(_hero(t), (1.0, 1.0, 0.0))
            self.assertEqual(_top(t), (1.0, 1.0, 0.0))
            self.assertEqual(shorts_intro.header_alpha(t), 0.0)
            self.assertEqual(shorts_intro.blur_weight(t), 1.0)
        # The fade-away grows to the 1.015 whisper scale.
        self.assertAlmostEqual(_hero(66 / FPS)[1], 1.0075, places=4)
        self.assertAlmostEqual(_hero(2.55)[1], 1.015, places=6)

    def test_frame_counts_and_bar_entrance(self):
        self.assertEqual(shorts_intro.blur_frames(FPS), 84)
        self.assertEqual(shorts_intro.chrome_frames(FPS), 87)
        self.assertEqual(shorts_intro.bar_enter_frame(FPS), 80)
        self.assertEqual(shorts_intro.header_alpha((shorts_intro.chrome_frames(FPS) - 1) / FPS), 1.0)
        self.assertEqual(shorts_intro.blur_weight(shorts_intro.blur_frames(FPS) / FPS), 0.0)
        self.assertGreater(shorts_intro.blur_weight((shorts_intro.blur_frames(FPS) - 1) / FPS), 0.0)

    def test_no_double_title_while_the_header_fades_in(self):
        for frame in range(0, shorts_intro.chrome_frames(FPS)):
            t = frame / FPS
            if shorts_intro.header_alpha(t) > 0.0:
                self.assertLess(_hero(t)[0], 0.04, f"frame {frame}")
                self.assertLess(_top(t)[0], 0.04, f"frame {frame}")
        self.assertLess(_hero(2.40)[0], 0.04)
        self.assertEqual(_hero(2.55)[0], 0.0)

    @unittest.skipUnless(_HAS_FFMPEG, "ffmpeg not available")
    def test_ffmpeg_blur_mask_matches_the_python_curve(self):
        n = shorts_intro.blur_frames(FPS)
        graph = (
            f"color=c=black:s=16x16:r={FPS},format=gray,trim=end_frame={n},"
            f"setpts=PTS-STARTPTS,geq=lum='{shorts_intro.blur_weight_expr()}'"
        )
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", graph, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            capture_output=True, check=True,
        )
        values = result.stdout[::256]
        self.assertEqual(len(values), n)
        for frame, value in enumerate(values):
            self.assertLessEqual(abs(value - 255 * shorts_intro.blur_weight(frame / FPS)), 1.0, f"frame {frame}")
        self.assertEqual(values[0], 255)
        self.assertEqual(values[-1], 0)


def _row_bands(alpha):
    """`[(y0, y1)]` runs of rows with any visible pixel in the `L` image `alpha`."""
    bands, start = [], None
    for y in range(alpha.height):
        lit = alpha.crop((0, y, alpha.width, y + 1)).getbbox() is not None
        if lit and start is None:
            start = y
        elif not lit and start is not None:
            bands.append((start, y))
            start = None
    if start is not None:
        bands.append((start, alpha.height))
    return bands


class IntroLayoutTest(unittest.TestCase):
    def setUp(self):
        self.style = overlay.load_style(config.TEMPLATES_DIR / "style_shorts_ranked.json")
        self.font = self.style["font_bold"]

    def _layout(self, copy, header_layer=None):
        return shorts_intro.build_intro_layout(copy, cw=CW, ch=CH, font_path=self.font, header_layer=header_layer)

    def _header_layer(self):
        return overlay.build_frame_overlay_image(
            self.style, include_borders=False, header_title="4TH GEN GIRL GROUPS",
            header_date="DEC 9", item_index=1, total_items=10, header_subtitle="TOP 10",
        )

    def _assert_lines_centered_and_safe(self, copy):
        layout = self._layout(copy)
        alpha = shorts_intro.render_chrome_frame(layout, 1.2).getchannel("A")
        bands = _row_bands(alpha)
        self.assertEqual(len(bands), int(bool(copy.top)) + len(layout.hero_lines), layout.hero_lines)
        for y0, y1 in bands:
            l, _, r, _ = alpha.crop((0, y0, CW, y1)).getbbox()
            self.assertLessEqual(abs((l + r) / 2 - CW / 2), 0.5, (copy, y0, l, r))
            self.assertGreaterEqual(l, shorts_intro.SAFE_MARGIN)
            self.assertLessEqual(r, CW - shorts_intro.SAFE_MARGIN)
            # Eye-line band, clear of the Shorts top icons and bottom captions.
            self.assertGreaterEqual(y0, 360)
            self.assertLessEqual(y1, 1620)
        hero_tops = [y0 for y0, _ in bands[int(bool(copy.top)):]]
        for upper, lower in zip(hero_tops, hero_tops[1:]):
            self.assertEqual(lower - upper, shorts_intro.hero_pitch(layout.hero_size))
        return layout

    def test_ranked_and_daily_titles_wrap_at_word_boundaries(self):
        ranked = shorts_intro.intro_copy(
            ranked=True, total_items=10, header_title="K-POP SONGS WITH NO OFFICIAL MV",
        )
        self.assertEqual(ranked, shorts_intro.IntroCopy("TOP 10", ("K-POP SONGS WITH NO OFFICIAL MV",)))
        layout = self._assert_lines_centered_and_safe(ranked)
        self.assertEqual(layout.hero_lines, ["K-POP SONGS WITH", "NO OFFICIAL MV"])
        self.assertIn(layout.hero_size, range(84, 95))

        daily = shorts_intro.intro_copy(ranked=False, intro_date="DEC 9, 2026", header_title="NEW K-POP TODAY")
        layout = self._assert_lines_centered_and_safe(daily)
        self.assertEqual(layout.hero_lines, ["NEW K-POP", "TODAY"])
        self.assertEqual(layout.hero_size, 94)

    def test_hero_pitch_spaces_ranked_and_daily_lines(self):
        self.assertEqual(shorts_intro.hero_pitch(86), 105)
        self.assertEqual(shorts_intro.hero_pitch(94), 112)

    def test_long_and_hangul_titles_stay_centered_inside_the_safe_zone(self):
        cases = [
            "THE MOST STREAMED FOURTH GENERATION GIRL GROUP SONGS OF ALL TIME",
            "SUPERCALIFRAGILISTICEXPIALIDOCIOUSLY",
            "블랙핑크 최고의 노래 모음 베스트",
            "4세대 걸그룹 최고의 히트곡",
        ]
        for title in cases:
            with self.subTest(title=title):
                copy = shorts_intro.IntroCopy("TOP 10", (title,))
                layout = self._assert_lines_centered_and_safe(copy)
                # Lines break only at word boundaries.
                self.assertEqual(" ".join(layout.hero_lines).split(), title.split())

    def test_explicit_lines_and_no_repeated_top_line(self):
        copy = shorts_intro.intro_copy(
            ranked=True, total_items=10, header_title="TOP 10 K-POP HITS",
            intro_title=["NON-MV BEAT", "THE MV"],
        )
        self.assertEqual(copy, shorts_intro.IntroCopy("TOP 10", ("NON-MV BEAT", "THE MV"), explicit_lines=True))
        layout = self._assert_lines_centered_and_safe(copy)
        self.assertEqual(layout.hero_lines, ["NON-MV BEAT", "THE MV"])
        self.assertEqual(
            shorts_intro.intro_copy(ranked=True, total_items=10, header_title="TOP 10 K-POP HITS").hero,
            ("K-POP HITS",),
        )
        self.assertEqual(
            shorts_intro.intro_copy(ranked=False, intro_date="DEC 9, 2026", header_title="DEC 9, 2026").hero,
            (),
        )

    def test_two_line_viral_short_titles_fit_the_safe_zone(self):
        for lines in (["K-POP SONGS WITH", "NO OFFICIAL MV"], ["K-POP SONGS WHERE", "NON-MV BEAT THE MV"]):
            with self.subTest(lines=lines):
                copy = shorts_intro.intro_copy(
                    ranked=True, total_items=10, header_title="NO OFFICIAL MV", intro_title=lines,
                )
                self.assertEqual(copy, shorts_intro.IntroCopy("TOP 10", tuple(lines), explicit_lines=True))
                layout = self._assert_lines_centered_and_safe(copy)
                self.assertEqual(layout.hero_lines, lines)

    def test_title_is_gone_before_the_header_shows(self):
        layout = self._layout(
            shorts_intro.IntroCopy("TOP 10", ("K-POP SONGS WITH NO OFFICIAL MV",)),
            header_layer=self._header_layer(),
        )
        header_rows = (0, 0, CW, 700)
        title_rows = (0, 700, CW, 1300)
        for frame in range(66, shorts_intro.chrome_frames(FPS)):
            alpha = shorts_intro.render_chrome_frame(layout, frame / FPS).getchannel("A")
            header_max = alpha.crop(header_rows).getextrema()[1]
            title_max = alpha.crop(title_rows).getextrema()[1]
            with self.subTest(frame=frame):
                if frame <= 72:
                    self.assertEqual(header_max, 0)
                if header_max > 0:
                    # Under 2% of full opacity: no readable second title.
                    self.assertLessEqual(title_max, 5)
                if frame >= 75:
                    self.assertEqual(title_max, 0)

    def test_last_chrome_frame_is_the_plain_header(self):
        header = self._header_layer()
        layout = self._layout(shorts_intro.IntroCopy("TOP 10", ("4TH GEN GIRL GROUPS",)), header_layer=header)
        last = shorts_intro.render_chrome_frame(layout, (shorts_intro.chrome_frames(FPS) - 1) / FPS)
        self.assertIsNone(ImageChops.difference(last, header).getbbox())


def _sha_tree(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(folder).iterdir())}


@unittest.skipUnless(_HAS_FFMPEG, "ffmpeg not available")
class ShortsLeadInPipelineTest(unittest.TestCase):
    """
    Clip 1 of a 10-song Short in a style with the cold-open intro gains a
    cache-safe pre-chorus lead-in. The ranked Shorts style opens with no intro.
    """

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.template_mp4 = _write_mp4_from_samples(
            _tone_segment(15.0, -10.0), str(Path(cls._tmp.name) / "template.mp4"),
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.raw_dir, self.clips_dir, self.charts_dir = root / "raw", root / "clips", root / "charts"
        for folder in (self.raw_dir, self.clips_dir, self.charts_dir):
            folder.mkdir()

    def _run(self, clip_start, intro_title=None, offline=False, style_path="style_shorts.json", clip_duration=6):
        """Render a 10-song ranked Short with mocked encoders; every clip starts at `clip_start`."""
        rows = []
        for rank in range(1, 11):
            video_id = f"vid{rank:08d}"
            raw = str(self.raw_dir / f"{video_id}_64p.mp4")
            shutil.copyfile(self.template_mp4, raw)
            self.addCleanup(encoding._forget_duration, raw)
            start = clip_start
            with mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)):
                encoding.write_raw_window(raw, f"{start:.2f}", f"{start + 15:.2f}")
            rows.append({
                "rank": str(rank), "title": f"Song {rank}", "artist": f"Act {rank}",
                "url": f"https://www.youtube.com/watch?v={video_id}", "peak": str(rank),
                "is_new_entry": "false", "start": f"{start:.2f}", "end": f"{start + 15:.2f}",
                "years_on_chart": "1", "release_date": "2026.12.04", "last_views": str(1000 - rank),
                "last_rank": str(rank), "views_baseline": "", "views_baseline_at": "",
            })
        csv_path = self.charts_dir / "scratch_top10.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        raw_before = _sha_tree(self.raw_dir)
        ext_calls, encode_calls, transition_calls = [], [], []

        def fake_extended(rank, url, start, end, out_path, min_height=None):
            ext_calls.append((rank, start, end, out_path))
            return _write_mp4_from_samples(_tone_segment(float(end) - float(start), -10.0), out_path)

        def fake_encode(style, raw_clip, **kwargs):
            encode_calls.append((raw_clip, kwargs))
            return f"seg_{kwargs['rank']}.mp4"

        def fake_transition(*args, **kwargs):
            transition_calls.append(kwargs)
            return "trans.mp4"

        def metadata(urls):
            return {
                u: {"views": 1000 - i, "release_year": 2026, "release_date": "2026.12.04", "title": "t", "channel": "c"}
                for i, u in enumerate(urls)
            }

        with contextlib.ExitStack() as stack:
            patch = stack.enter_context
            patch(mock.patch.object(config, "CHARTS_DIR", self.charts_dir))
            patch(mock.patch.object(encoding, "RAW_CACHE_DIR", str(self.raw_dir)))
            patch(mock.patch.object(pipeline, "CLIPS_DIR", str(self.clips_dir)))
            patch(mock.patch.object(pipeline, "_select_backend", return_value=(metadata, lambda *a, **k: [])))
            patch(mock.patch.object(pipeline, "detect_render_backend", return_value=None))
            patch(mock.patch.object(pipeline, "ensure_raw_quality", side_effect=lambda *a, **k: a[4]))
            patch(mock.patch.object(pipeline, "pick_clip", side_effect=AssertionError("pick_clip")))
            patch(mock.patch.object(pipeline, "download_song", side_effect=AssertionError("download_song")))
            patch(mock.patch.object(encoding, "download_extended_clip", side_effect=fake_extended))
            patch(mock.patch("render.studio_audio.should_pair_studio_audio", return_value=False))
            patch(mock.patch.object(pipeline, "encode_song", side_effect=fake_encode))
            patch(mock.patch.object(pipeline, "encode_transition", side_effect=fake_transition))
            patch(mock.patch.object(
                pipeline.shorts_hook, "encode_shorts_hook",
                side_effect=lambda style, hook_song, hook_raw_clip, **kw: (kw["out_path"], 96),
            ))
            patch(mock.patch.object(
                pipeline.shorts_hook, "encode_hook_transition",
                side_effect=lambda *args, **kw: (transition_calls.append(kw), kw["out_path"])[1],
            ))
            patch(mock.patch.object(
                pipeline.shorts_hook, "encode_loop_transition",
                side_effect=lambda *args, **kw: (transition_calls.append(kw), kw["out_path"])[1],
            ))
            patch(mock.patch.object(
                pipeline.shorts_hook, "split_hook_and_countdown",
                side_effect=lambda raw_clip, hook_out, cd_out, **kw: (raw_clip, raw_clip),
            ))
            patch(mock.patch.object(
                pipeline.shorts_hook, "extract_countdown_segment",
                side_effect=lambda raw_clip, out_path, **kw: raw_clip,
            ))
            concat = patch(mock.patch.object(pipeline, "concatenate_clips"))
            patch(mock.patch.object(pipeline, "save_run_state"))
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run_pipeline(
                    csv_file=str(csv_path), style_path=style_path, clip_duration=clip_duration,
                    header_title="4TH GEN GIRL GROUPS", offline=offline, download_workers=1, encode_workers=1,
                    intro_title=intro_title,
                )

        # The shared raw clips and their .window sidecars stay byte-identical.
        self.assertEqual(_sha_tree(self.raw_dir), raw_before)
        meta = json.loads(next(self.clips_dir.rglob("render_meta.json")).read_text())
        self.assertEqual(concat.call_args.kwargs["metadata"], render_meta.container_tags(meta))
        self.concat = concat
        if style_path == "style_shorts_ranked.json":
            return encode_calls, transition_calls, ext_calls, concat, meta
        intro_calls = [kw for _, kw in encode_calls if kw.get("shorts_intro") is not None]
        self.assertEqual(len(intro_calls), 1)
        self.assertEqual(concat.call_args.args[0][0].video_path, f"seg_{intro_calls[0]['rank']}.mp4")
        expected_intro = (
            shorts_intro.IntroCopy("TOP 10", ("4TH GEN GIRL GROUPS",)) if intro_title is None
            else shorts_intro.IntroCopy("TOP 10", tuple(intro_title), explicit_lines=True)
        )
        self.assertEqual(intro_calls[0]["shorts_intro"], expected_intro)
        self.assertEqual(len(ext_calls), 1)
        self.assertEqual(Path(ext_calls[0][3]).parent.parent, self.clips_dir)
        clip1_raw = next(raw for raw, kw in encode_calls if kw.get("shorts_intro") is not None)
        self.assertEqual(Path(clip1_raw).parent.parent, self.clips_dir)
        return encode_calls, transition_calls, ext_calls[0], intro_calls[0], meta

    def test_full_lead_in_adds_to_the_natural_runtime(self):
        encode_calls, transitions, ext, clip1, meta = self._run(clip_start=60.0)
        self.assertEqual((ext[1], ext[2]), ("57.40", "66.00"))
        self.assertAlmostEqual(clip1["max_duration"], 8.6, places=6)
        self.assertAlmostEqual(meta["intro_duration"], 2.6, places=6)
        others = [kw["max_duration"] for _, kw in encode_calls if kw.get("shorts_intro") is None]
        self.assertEqual(others, [6.0] * 9)
        self.assertEqual(len(transitions), 9)
        runtime = clip1["max_duration"] + sum(others) - 9 * 0.4
        # Nine 6 s clips plus Clip 1's 6 s chorus and 2.6 s lead-in, less nine 0.4 s fades.
        self.assertAlmostEqual(runtime, 59.0, places=6)

    def test_offline_csv_short_keeps_the_lead_in(self):
        _, _, ext, clip1, meta = self._run(clip_start=60.0, offline=True)
        self.assertEqual((ext[1], ext[2]), ("57.40", "66.00"))
        self.assertAlmostEqual(clip1["max_duration"], 8.6, places=6)
        self.assertAlmostEqual(meta["intro_duration"], 2.6, places=6)

    def test_lead_in_clamps_at_the_start_of_the_video(self):
        _, _, ext, clip1, meta = self._run(clip_start=1.5)
        self.assertEqual((ext[1], ext[2]), ("0.00", "7.50"))
        self.assertAlmostEqual(clip1["max_duration"], 7.5, places=6)
        self.assertAlmostEqual(meta["intro_duration"], 1.5, places=6)

    def test_intro_title_lines_reach_the_intro_of_a_csv_short(self):
        lines = ["K-POP SONGS WHERE", "NON-MV BEAT THE MV"]
        _, _, _, clip1, _ = self._run(clip_start=60.0, intro_title=lines)
        self.assertEqual(clip1["header_title"], "4TH GEN GIRL GROUPS")

    def test_shorts_without_a_cold_open_block_keep_the_intro_edge_fades(self):
        encode_calls, _, _, _, _ = self._run(clip_start=60.0)
        self.assertNotIn("cold_open", overlay.load_style(config.TEMPLATES_DIR / "style_shorts.json"))
        by_rank = {int(kw["rank"]): kw for _, kw in encode_calls}
        self.assertEqual(by_rank[10]["video_fade_in_duration"], pipeline.DEFAULT_VIDEO_FADE_IN)
        self.assertEqual(by_rank[1]["video_fade_out_duration"], pipeline.DEFAULT_VIDEO_FADE_OUT)
        self.assertEqual(self.concat.call_args.kwargs["fade_in_duration"], shorts_intro.AUDIO_FADE_IN)
        self.assertEqual(self.concat.call_args.kwargs["fade_out_duration"], pipeline.DEFAULT_AUDIO_FADE_OUT)

    def test_ranked_short_opens_on_the_chorus_with_no_intro_and_hard_edges(self):
        encode_calls, transitions, ext_calls, concat, meta = self._run(
            clip_start=60.0, style_path="style_shorts_ranked.json", clip_duration=4.5,
        )
        # No lead-in download, no blurred cold-open intro chrome: opens with 3.2 s #2 hook + 0.4 s crossfade into #10.
        self.assertEqual(ext_calls, [])
        self.assertTrue(all("shorts_intro" not in kw for _, kw in encode_calls))
        self.assertAlmostEqual(meta["intro_duration"], 3.6, places=6)
        self.assertEqual(meta["intro_overlay_duration"], 0.0)
        by_rank = {int(kw["rank"]): kw for _, kw in encode_calls}
        self.assertEqual(set(by_rank), set(range(1, 11)))
        self.assertTrue(all(kw["max_duration"] == 4.5 for kw in by_rank.values()))
        # Hook piece leads assembly with a 0.4 s crossfade into rank 10; rank 10 trims its head for the crossfade.
        pieces = concat.call_args.args[0]
        self.assertEqual(len(pieces), 11)
        self.assertTrue(pieces[0].video_path.endswith("seg_shorts_hook.mp4"))
        self.assertTrue(pieces[0].transition_after.endswith("trans_shorts_hook.mp4"))
        self.assertAlmostEqual(pieces[0].tail_trim, 0.4, places=6)
        self.assertEqual(pieces[1].video_path, "seg_10.mp4")
        self.assertAlmostEqual(by_rank[10]["head_trim"], 0.4, places=6)
        self.assertAlmostEqual(by_rank[1]["tail_trim"], 0.4, places=6)
        self.assertTrue(pieces[-1].loop_transition.endswith("trans_shorts_loop.mp4"))
        self.assertNotIn("video_fade_in_duration", by_rank[10])
        self.assertNotIn("video_fade_out_duration", by_rank[1])
        self.assertEqual(concat.call_args.kwargs["fade_in_duration"], 0.05)
        self.assertEqual(concat.call_args.kwargs["fade_out_duration"], 0.45)
        self.assertEqual(len(transitions), 11)
        runtime = sum(kw["max_duration"] for kw in by_rank.values()) - 9 * 0.4
        self.assertAlmostEqual(runtime, 41.4, places=6)

    def test_runtime_budget_shrinks_the_lead_in_only_near_the_shorts_limit(self):
        self.assertEqual(shorts_intro.MAX_SHORT_RUNTIME, 179.0)
        self.assertEqual(shorts_intro.pre_roll_budget(10, 6.0, 0.4), 2.6)
        self.assertEqual(shorts_intro.pre_roll_budget(1, 9.0, 0.4), 2.6)
        # Shorts past a minute keep their natural runtime and the full lead-in.
        self.assertEqual(shorts_intro.pre_roll_budget(10, 6.5, 0.4), 2.6)
        self.assertEqual(shorts_intro.pre_roll_budget(15, 9.0, 0.4), 2.6)
        # 20 x 9.3 s less 19 x 0.4 s fades runs 178.4 s, leaving 0.6 s under the limit.
        self.assertAlmostEqual(shorts_intro.pre_roll_budget(20, 9.3, 0.4), 0.6, places=6)
        self.assertEqual(shorts_intro.pre_roll_budget(20, 9.5, 0.4), 0.0)
        self.assertAlmostEqual(shorts_intro.pre_roll_budget(10, 6.2, 0.4, max_runtime=59.5), 1.1, places=6)


class IntroTitleOptionTest(unittest.TestCase):
    """`run.py csv|search|chart --intro-title` reaches run_pipeline as the chart's intro_title shape."""

    def _pipeline_kwargs(self, *args):
        argv = ["run.py", "csv", "--file", "short.csv", "--offline", *args]
        with mock.patch("sys.argv", argv), \
             mock.patch.object(run.config, "configure_console"), \
             mock.patch.object(run, "ensure_yt_dlp_up_to_date"), \
             mock.patch.object(run, "run_pipeline") as run_pipeline:
            run.main()
        return run_pipeline.call_args.kwargs

    def test_repeated_option_sets_each_line(self):
        kwargs = self._pipeline_kwargs(
            "--header-title", "NO OFFICIAL MV",
            "--intro-title", "K-POP SONGS WITH", "--intro-title", "NO OFFICIAL MV",
        )
        self.assertEqual(kwargs["intro_title"], ["K-POP SONGS WITH", "NO OFFICIAL MV"])
        self.assertEqual(kwargs["header_title"], "NO OFFICIAL MV")

    def test_single_value_wraps_and_unset_keeps_the_chart_title(self):
        self.assertEqual(
            self._pipeline_kwargs("--intro-title", "K-POP SONGS WITH NO OFFICIAL MV")["intro_title"],
            "K-POP SONGS WITH NO OFFICIAL MV",
        )
        self.assertNotIn("intro_title", self._pipeline_kwargs("--header-title", "NO OFFICIAL MV"))


if __name__ == "__main__":
    unittest.main()
