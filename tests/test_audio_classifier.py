import array
import hashlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import requests

from . import context  # noqa: F401
from render import audio_classifier
from shared import config, shutdown


def _make_probs(n_frames, *, music=0.90, vocal=0.03, speech=0.01, sfx=0.01, score_instr=0.05):
    rows = []
    for _ in range(n_frames):
        row = [0.0] * 521
        row[132] = music
        row[24] = vocal
        row[0] = speech
        row[498] = sfx
        row[133] = score_instr
        rows.append(row)
    return rows


class _FakeResponse:
    def __init__(self, payload: bytes, *, status_error: Exception | None = None, chunk_size: int = 8):
        self._payload = payload
        self._status_error = status_error
        self._chunk_size = chunk_size

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        if self._status_error is not None:
            raise self._status_error

    def iter_content(self, chunk_size=65536):
        step = min(self._chunk_size, chunk_size)
        for offset in range(0, len(self._payload), step):
            yield self._payload[offset : offset + step]


class ConfigCachePathTest(unittest.TestCase):
    def test_user_cache_dir_and_yamnet_model_path_with_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            override = f"  {tmp}/custom-cache  "
            with mock.patch.dict(os.environ, {"SONGRANKING_CACHE_DIR": override}):
                expected_dir = Path(tmp) / "custom-cache"
                self.assertEqual(config.user_cache_dir(), expected_dir)
                self.assertEqual(
                    config.yamnet_model_path(),
                    expected_dir / "models" / "yamnet.onnx",
                )

    def test_user_cache_dir_defaults_under_home_when_env_unset(self):
        with mock.patch.dict(os.environ, {"SONGRANKING_CACHE_DIR": ""}):
            expected_dir = Path.home() / ".cache" / "SongRanking"
            self.assertEqual(config.user_cache_dir(), expected_dir)
            self.assertEqual(
                config.yamnet_model_path(),
                expected_dir / "models" / "yamnet.onnx",
            )


class ModelDownloadAndSessionTest(unittest.TestCase):
    def setUp(self):
        audio_classifier.reset_session()

    def tearDown(self):
        audio_classifier.reset_session()

    def test_ensure_yamnet_model_reuses_valid_cached_file_without_http(self):
        payload = b"valid-yamnet-onnx-payload"
        digest = hashlib.sha256(payload).hexdigest()
        sources = (("https://example.invalid/primary.onnx", digest),)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models" / "yamnet.onnx"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)

            with (
                mock.patch.object(audio_classifier, "MODEL_SOURCES", sources),
                mock.patch.object(audio_classifier, "EXPECTED_SHA256S", frozenset({digest})),
                mock.patch.object(audio_classifier.requests, "get") as mock_get,
            ):
                resolved = audio_classifier.ensure_yamnet_model(target)
                self.assertEqual(resolved, target)
                mock_get.assert_not_called()

    def test_ensure_yamnet_model_downloads_atomically_and_verifies_sha256(self):
        payload = b"primary-model-bytes-1234567890"
        digest = hashlib.sha256(payload).hexdigest()
        sources = (("https://example.invalid/primary.onnx", digest),)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models" / "yamnet.onnx"
            with (
                mock.patch.object(audio_classifier, "MODEL_SOURCES", sources),
                mock.patch.object(audio_classifier, "EXPECTED_SHA256S", frozenset({digest})),
                mock.patch.object(
                    audio_classifier.requests,
                    "get",
                    return_value=_FakeResponse(payload),
                ) as mock_get,
            ):
                resolved = audio_classifier.ensure_yamnet_model(target)
                self.assertEqual(resolved, target)
                self.assertEqual(target.read_bytes(), payload)
                self.assertEqual(list(target.parent.iterdir()), [target])
                mock_get.assert_called_once()

    def test_ensure_yamnet_model_falls_back_to_mirror_on_http_error(self):
        mirror_payload = b"mirror-model-bytes-abcdef"
        primary_digest = hashlib.sha256(b"primary").hexdigest()
        mirror_digest = hashlib.sha256(mirror_payload).hexdigest()
        sources = (
            ("https://example.invalid/primary.onnx", primary_digest),
            ("https://example.invalid/mirror.onnx", mirror_digest),
        )

        def fake_get(url, stream=True, timeout=30.0):
            if "primary" in url:
                return _FakeResponse(b"", status_error=requests.HTTPError("HTTP 503"))
            return _FakeResponse(mirror_payload)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models" / "yamnet.onnx"
            with (
                mock.patch.object(audio_classifier, "MODEL_SOURCES", sources),
                mock.patch.object(
                    audio_classifier,
                    "EXPECTED_SHA256S",
                    frozenset({primary_digest, mirror_digest}),
                ),
                mock.patch.object(audio_classifier.requests, "get", side_effect=fake_get),
            ):
                resolved = audio_classifier.ensure_yamnet_model(target)
                self.assertEqual(resolved, target)
                self.assertEqual(target.read_bytes(), mirror_payload)
                self.assertEqual(list(target.parent.iterdir()), [target])

    def test_ensure_yamnet_model_falls_back_to_mirror_on_sha256_mismatch(self):
        mirror_payload = b"mirror-verified-bytes"
        primary_digest = hashlib.sha256(b"expected-primary").hexdigest()
        mirror_digest = hashlib.sha256(mirror_payload).hexdigest()
        sources = (
            ("https://example.invalid/primary.onnx", primary_digest),
            ("https://example.invalid/mirror.onnx", mirror_digest),
        )

        def fake_get(url, stream=True, timeout=30.0):
            if "primary" in url:
                return _FakeResponse(b"corrupted-primary-bytes")
            return _FakeResponse(mirror_payload)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models" / "yamnet.onnx"
            with (
                mock.patch.object(audio_classifier, "MODEL_SOURCES", sources),
                mock.patch.object(
                    audio_classifier,
                    "EXPECTED_SHA256S",
                    frozenset({primary_digest, mirror_digest}),
                ),
                mock.patch.object(audio_classifier.requests, "get", side_effect=fake_get),
            ):
                resolved = audio_classifier.ensure_yamnet_model(target)
                self.assertEqual(resolved, target)
                self.assertEqual(target.read_bytes(), mirror_payload)
                self.assertEqual(list(target.parent.iterdir()), [target])

    def test_ensure_yamnet_model_raises_when_all_sources_fail_and_cleans_temps(self):
        sources = (
            ("https://example.invalid/primary.onnx", "0" * 64),
            ("https://example.invalid/mirror.onnx", "1" * 64),
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models" / "yamnet.onnx"
            with (
                mock.patch.object(audio_classifier, "MODEL_SOURCES", sources),
                mock.patch.object(audio_classifier, "EXPECTED_SHA256S", frozenset({"0" * 64, "1" * 64})),
                mock.patch.object(
                    audio_classifier.requests,
                    "get",
                    return_value=_FakeResponse(b"wrong-content"),
                ),
            ):
                with self.assertRaises(RuntimeError):
                    audio_classifier.ensure_yamnet_model(target)
                self.assertFalse(target.exists())
                self.assertEqual(list(target.parent.iterdir()), [])

    def test_ensure_yamnet_model_aborts_on_shutdown_before_and_during_download(self):
        payload = b"0123456789abcdef" * 4
        digest = hashlib.sha256(payload).hexdigest()
        sources = (("https://example.invalid/primary.onnx", digest),)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models" / "yamnet.onnx"
            with (
                mock.patch.object(audio_classifier, "MODEL_SOURCES", sources),
                mock.patch.object(audio_classifier, "EXPECTED_SHA256S", frozenset({digest})),
                mock.patch.object(shutdown, "requested", return_value=True),
                mock.patch.object(audio_classifier.requests, "get") as mock_get,
            ):
                with self.assertRaises(RuntimeError):
                    audio_classifier.ensure_yamnet_model(target)
                mock_get.assert_not_called()
                self.assertFalse(target.exists())

            calls = {"count": 0}

            def stop_on_second_chunk():
                calls["count"] += 1
                return calls["count"] >= 3

            with (
                mock.patch.object(audio_classifier, "MODEL_SOURCES", sources),
                mock.patch.object(audio_classifier, "EXPECTED_SHA256S", frozenset({digest})),
                mock.patch.object(shutdown, "requested", side_effect=stop_on_second_chunk),
                mock.patch.object(
                    audio_classifier.requests,
                    "get",
                    return_value=_FakeResponse(payload, chunk_size=8),
                ),
            ):
                with self.assertRaises(RuntimeError):
                    audio_classifier.ensure_yamnet_model(target)
                self.assertFalse(target.exists())
                self.assertEqual(list(target.parent.iterdir()), [])

    def test_get_session_raises_helpful_error_when_onnxruntime_missing(self):
        real_import = __import__

        def missing_ort(name, *args, **kwargs):
            if name == "onnxruntime":
                raise ImportError("No module named 'onnxruntime'")
            return real_import(name, *args, **kwargs)

        with (
            mock.patch.dict(sys.modules, {"onnxruntime": None}),
            mock.patch("builtins.__import__", side_effect=missing_ort),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                audio_classifier._get_session()
            self.assertIn("pip install -r requirements.txt", str(ctx.exception))

    def test_get_session_configures_cpu_threads_reuses_invalidates_and_resets(self):
        created = []

        class _FakeSessionOptions:
            def __init__(self):
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0

        class _FakeInferenceSession:
            def __init__(self, path, sess_options=None, providers=None):
                self.path = path
                self.sess_options = sess_options
                self.providers = providers
                created.append(self)

        fake_ort = types.SimpleNamespace(
            SessionOptions=_FakeSessionOptions,
            InferenceSession=_FakeInferenceSession,
        )

        with tempfile.TemporaryDirectory() as tmp:
            model_a = Path(tmp) / "a.onnx"
            model_b = Path(tmp) / "b.onnx"
            model_a.write_bytes(b"a")
            model_b.write_bytes(b"b")

            with (
                mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}),
                mock.patch.object(audio_classifier, "ensure_yamnet_model", side_effect=lambda p=None: Path(p)),
            ):
                s1 = audio_classifier._get_session(model_a)
                s2 = audio_classifier._get_session(model_a)
                self.assertIs(s1, s2)
                self.assertEqual(len(created), 1)
                self.assertEqual(s1.providers, ["CPUExecutionProvider"])
                self.assertEqual(s1.sess_options.intra_op_num_threads, 2)
                self.assertEqual(s1.sess_options.inter_op_num_threads, 1)

                s3 = audio_classifier._get_session(model_b)
                self.assertIsNot(s3, s1)
                self.assertEqual(len(created), 2)

                audio_classifier.reset_session()
                s4 = audio_classifier._get_session(model_b)
                self.assertIsNot(s4, s3)
                self.assertEqual(len(created), 3)


class FrameSlicingAndAnalyzePcmTest(unittest.TestCase):
    def test_complete_frame_count_exact_values(self):
        self.assertEqual(audio_classifier.complete_frame_count(0), 0)
        self.assertEqual(audio_classifier.complete_frame_count(100), 1)
        self.assertEqual(audio_classifier.complete_frame_count(15360), 1)
        self.assertEqual(audio_classifier.complete_frame_count(144_000), 17)
        self.assertEqual(audio_classifier.complete_frame_count(240_000), 30)

    def test_analyze_pcm_rejects_non_16khz_and_handles_empty(self):
        with self.assertRaises(ValueError):
            audio_classifier.analyze_pcm(array.array("h", [0] * 1600), sample_rate=8000)

        with mock.patch.object(audio_classifier, "_get_session") as mock_sess:
            profile = audio_classifier.analyze_pcm(array.array("h"), sample_rate=16000)
            self.assertEqual(profile.duration, 0.0)
            self.assertEqual(profile.music, ())
            self.assertEqual(profile.track_vocal_p90, 0.0)
            mock_sess.assert_not_called()

    def test_analyze_pcm_raises_runtime_error_when_numpy_and_onnxruntime_missing(self):
        real_import = __import__

        def missing_deps(name, *args, **kwargs):
            if name in ("numpy", "onnxruntime"):
                raise ModuleNotFoundError(f"No module named '{name}'")
            return real_import(name, *args, **kwargs)

        with (
            mock.patch.dict(sys.modules, {"numpy": None, "onnxruntime": None}),
            mock.patch("builtins.__import__", side_effect=missing_deps),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                audio_classifier.analyze_pcm(array.array("h", [100] * 16000), sample_rate=16000)
            self.assertIn("pip install -r requirements.txt", str(ctx.exception))

    def test_analyze_pcm_slices_trailing_padded_frame_for_15s_and_9s_clips(self):
        for total_samples, raw_frames, expected_complete, clip_dur in (
            (240_000, 31, 30, 15.0),
            (144_000, 18, 17, 9.0),
        ):
            probs = _make_probs(raw_frames, music=0.95, vocal=0.04)
            # Trailing zero-padded frame drops Music sharply.
            probs[-1][132] = 0.05
            seen_inputs = []

            class _FakeSession:
                def run(self, outputs, feeds):
                    seen_inputs.append((outputs, feeds["waveform"]))
                    return [probs]

            samples = array.array("h", [16384] * total_samples)
            with mock.patch.object(audio_classifier, "_get_session", return_value=_FakeSession()):
                profile = audio_classifier.analyze_pcm(samples, sample_rate=16000)

            self.assertEqual(len(profile.music), expected_complete)
            self.assertAlmostEqual(profile.duration, clip_dur, places=3)
            self.assertEqual(seen_inputs[0][0], ["output_0"])
            self.assertAlmostEqual(float(seen_inputs[0][1][0]), 0.5, places=4)

            metrics = audio_classifier.measure_semantic_window(profile, 0.0, clip_dur)
            self.assertIsNotNone(metrics)
            self.assertEqual(metrics.n_frames, expected_complete)
            self.assertGreaterEqual(metrics.music_mean, 0.90)
            self.assertGreaterEqual(metrics.worst_2s_music, 0.90)
            self.assertEqual(audio_classifier.semantic_gate_reasons(metrics, track_vocal_p90=None), [])

    def test_analyze_pcm_accepts_float32_waveform_and_numpy_probs(self):
        import numpy as np

        probs = np.asarray(_make_probs(18, music=0.94, vocal=0.05), dtype=np.float32)
        probs[-1, 132] = 0.04
        seen_wave = []

        class _FakeSession:
            def run(self, outputs, feeds):
                seen_wave.append(feeds["waveform"])
                return [probs]

        wave_in = np.full(144_000, 0.25, dtype=np.float32)
        with mock.patch.object(audio_classifier, "_get_session", return_value=_FakeSession()):
            profile = audio_classifier.analyze_pcm(wave_in, sample_rate=16000)

        self.assertEqual(len(profile.music), 17)
        self.assertEqual(seen_wave[0].dtype, np.float32)
        self.assertAlmostEqual(float(seen_wave[0][0]), 0.25, places=5)
        self.assertAlmostEqual(profile.music[0], 0.94, places=5)


class SemanticGateCalibrationTest(unittest.TestCase):
    def test_rejects_siren_vehicle_explosion_intro(self):
        probs = _make_probs(30, music=0.92, vocal=0.02)
        for f in range(2, 7):
            probs[f][132] = 0.15
            probs[f][317] = 0.72
            probs[f][420] = 0.58
        profile = audio_classifier.build_profile_from_probs(probs, duration=15.0)
        metrics = audio_classifier.measure_semantic_window(profile, 0.0, 15.0)
        reasons = audio_classifier.semantic_gate_reasons(metrics, track_vocal_p90=None)
        self.assertTrue(any(r.startswith("sem_drop_2s(") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("sem_non_song(") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("sem_non_song_run(") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("sem_sfx(") for r in reasons), reasons)

    def test_rejects_car_horn_glass_and_clang_crash_sfx(self):
        probs = _make_probs(30, music=0.90, vocal=0.03)
        for f in range(18, 28):
            probs[f][132] = 0.25
            probs[f][303] = 0.62
            probs[f][435] = 0.54
            probs[f][478] = 0.49
        profile = audio_classifier.build_profile_from_probs(probs, duration=15.0)
        metrics = audio_classifier.measure_semantic_window(profile, 0.0, 15.0)
        reasons = audio_classifier.semantic_gate_reasons(metrics, track_vocal_p90=None)
        self.assertTrue(any(r.startswith("sem_low_music(") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("sem_drop_2s(") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("sem_sfx(") for r in reasons), reasons)

    def test_rejects_black_screen_crowd_drop(self):
        probs = _make_probs(30, music=0.88, vocal=0.04)
        for f in range(6, 10):
            probs[f][132] = 0.02
            probs[f][64] = 0.60
            probs[f][0] = 0.45
        profile = audio_classifier.build_profile_from_probs(probs, duration=15.0)
        metrics = audio_classifier.measure_semantic_window(profile, 0.0, 15.0)
        reasons = audio_classifier.semantic_gate_reasons(metrics, track_vocal_p90=None)
        self.assertTrue(any(r.startswith("sem_drop_2s(") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("sem_non_song_run(") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("sem_speech_dom(") for r in reasons), reasons)

    def test_rejects_dialogue_acting_scene(self):
        probs = _make_probs(30, music=0.84, vocal=0.05)
        for f in range(5, 10):
            probs[f][132] = 0.11
            probs[f][0] = 0.78
            probs[f][2] = 0.52
        profile = audio_classifier.build_profile_from_probs(probs, duration=15.0)
        metrics = audio_classifier.measure_semantic_window(profile, 0.0, 15.0)
        reasons = audio_classifier.semantic_gate_reasons(metrics, track_vocal_p90=None)
        self.assertTrue(any(r.startswith("sem_drop_2s(") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("sem_non_song_run(") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("sem_speech(") for r in reasons), reasons)
        self.assertTrue(any(r.startswith("sem_speech_dom(") for r in reasons), reasons)

    def test_rejects_non_vocal_organ_western_score_and_dance_break_vs_chorus(self):
        scenarios = (
            ("organ_interlude", 147, 0.001, 0.030),
            ("western_score", 265, 0.003, 0.058),
            ("dance_break", 133, 0.002, 0.040),
        )
        for name, instr_idx, non_vocal, chorus_vocal in scenarios:
            with self.subTest(name=name):
                # 0..30s non-vocal section (frames 0..62), 30..60s vocal chorus (frames 63..124).
                probs = _make_probs(125, music=0.88, vocal=chorus_vocal)
                for f in range(63):
                    probs[f][24] = non_vocal
                    probs[f][instr_idx] = 0.72
                profile = audio_classifier.build_profile_from_probs(probs, duration=60.0)
                self.assertGreaterEqual(profile.track_vocal_p90, 0.020)

                non_vocal_metrics = audio_classifier.measure_semantic_window(profile, 5.0, 15.0)
                chorus_metrics = audio_classifier.measure_semantic_window(profile, 35.0, 15.0)

                non_vocal_reasons = audio_classifier.semantic_gate_reasons(
                    non_vocal_metrics, profile.track_vocal_p90,
                )
                self.assertTrue(
                    any(r.startswith("non_vocal_score(") for r in non_vocal_reasons),
                    non_vocal_reasons,
                )
                self.assertEqual(
                    audio_classifier.semantic_gate_reasons(
                        non_vocal_metrics, profile.track_vocal_p90, allow_low_vocal=True,
                    ),
                    [],
                )
                self.assertEqual(
                    audio_classifier.semantic_gate_reasons(chorus_metrics, profile.track_vocal_p90),
                    [],
                )
                self.assertGreater(
                    audio_classifier.score_semantic_window(chorus_metrics, profile.track_vocal_p90),
                    audio_classifier.score_semantic_window(non_vocal_metrics, profile.track_vocal_p90),
                )

    def test_zero_false_positive_controls_pass(self):
        # Rap control with low track_vocal_p90 (< 0.020).
        rap_probs = _make_probs(30, music=0.96, vocal=0.008, speech=0.04)
        rap_profile = audio_classifier.build_profile_from_probs(rap_probs, duration=15.0)
        self.assertLess(rap_profile.track_vocal_p90, 0.020)
        rap_metrics = audio_classifier.measure_semantic_window(rap_profile, 0.0, 15.0)
        self.assertEqual(
            audio_classifier.semantic_gate_reasons(rap_metrics, rap_profile.track_vocal_p90),
            [],
        )

        # Ballad control with piano accompaniment and steady vocals.
        ballad_probs = _make_probs(30, music=0.84, vocal=0.035, score_instr=0.45)
        ballad_profile = audio_classifier.build_profile_from_probs(ballad_probs, duration=15.0)
        ballad_metrics = audio_classifier.measure_semantic_window(ballad_profile, 0.0, 15.0)
        self.assertEqual(
            audio_classifier.semantic_gate_reasons(ballad_metrics, ballad_profile.track_vocal_p90),
            [],
        )

        # Heavy EDM control with low track_vocal_p90 (0.013 < 0.020).
        edm_probs = _make_probs(30, music=0.96, vocal=0.003)
        for f in range(5):
            edm_probs[f][24] = 0.013
        edm_profile = audio_classifier.build_profile_from_probs(edm_probs, duration=15.0)
        self.assertLess(edm_profile.track_vocal_p90, 0.020)
        edm_metrics = audio_classifier.measure_semantic_window(edm_profile, 0.0, 15.0)
        self.assertEqual(
            audio_classifier.semantic_gate_reasons(edm_metrics, edm_profile.track_vocal_p90),
            [],
        )

        # Music of Asia (255) rescues frames where Music (132) dips.
        asia_probs = _make_probs(30, music=0.28, vocal=0.03)
        for row in asia_probs:
            row[255] = 0.85
        asia_profile = audio_classifier.build_profile_from_probs(asia_probs, duration=15.0)
        asia_metrics = audio_classifier.measure_semantic_window(asia_profile, 0.0, 15.0)
        self.assertGreaterEqual(asia_metrics.music_mean, 0.85)
        self.assertEqual(
            audio_classifier.semantic_gate_reasons(asia_metrics, track_vocal_p90=None),
            [],
        )

        # Electronic synth riser Zing (491 = 0.74) with Music (132 = 0.86) never triggers SFX.
        synth_probs = _make_probs(30, music=0.86, vocal=0.02, sfx=0.0)
        for row in synth_probs:
            row[491] = 0.74
        synth_profile = audio_classifier.build_profile_from_probs(synth_probs, duration=15.0)
        synth_metrics = audio_classifier.measure_semantic_window(synth_profile, 0.0, 15.0)
        self.assertEqual(synth_metrics.sfx_max, 0.0)
        self.assertEqual(synth_metrics.sfx_dom_frames, 0)
        self.assertEqual(
            audio_classifier.semantic_gate_reasons(synth_metrics, track_vocal_p90=None),
            [],
        )


if __name__ == "__main__":
    unittest.main()
