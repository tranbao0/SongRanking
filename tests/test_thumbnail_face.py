import contextlib
import importlib.util
import io
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageFilter

from . import context  # noqa: F401
from render import face_detect, thumbnail

SHARP_FACELESS = (200, 60, 60)
SOFT_FACE = (60, 200, 60)
SOFTER_FACE = (60, 60, 200)


def flat(color, size=(1280, 720)):
    return Image.new("RGB", size, color)


def face_at(x0, y0, x1, y1, *, score=0.93, nose_x=None):
    """A front face in source pixels; on a flat 1280 x 720 frame the hero panel shifts x by +246."""
    w = x1 - x0
    eye_y = y0 + 0.4 * (y1 - y0)
    right_eye = (x0 + 0.3 * w, eye_y)
    left_eye = (x0 + 0.7 * w, eye_y)
    nose = (x0 + 0.5 * w if nose_x is None else nose_x, y0 + 0.6 * (y1 - y0))
    mouth_y = y0 + 0.8 * (y1 - y0)
    return face_detect.Face(
        box=(x0, y0, x1, y1),
        score=score,
        landmarks=(right_eye, left_eye, nose, (x0 + 0.35 * w, mouth_y), (x0 + 0.65 * w, mouth_y)),
    )


CLEAR_FACE = face_at(500, 150, 650, 330)


def faces_by_color(mapping):
    def detect(img):
        return list(mapping.get(img.convert("RGB").getpixel((0, 0)), []))
    return detect


class HeroFaceBoxTest(unittest.TestCase):

    def box_for(self, face):
        with mock.patch.object(face_detect, "detect_faces", return_value=[face]):
            return thumbnail.hero_face_box(flat((90, 90, 90)))

    def test_clear_face_maps_into_the_thumbnail_hero_panel(self):
        box = self.box_for(CLEAR_FACE)
        self.assertIsNotNone(box)
        x0, y0, x1, y1 = box
        self.assertAlmostEqual(x0, 746.0, delta=1.0)
        self.assertAlmostEqual(y0, 150.0, delta=1.0)
        self.assertAlmostEqual(x1 - x0, 150.0, delta=1.0)

    def test_faces_under_the_slab_or_in_the_timestamp_zone_do_not_count(self):
        under_slab = face_at(180, 150, 330, 330)
        self.assertLess(180 + 246, thumbnail.slab_right_x(150))
        self.assertIsNone(self.box_for(under_slab))

        in_timestamp_zone = face_at(800, 540, 920, 700)
        self.assertGreater(920 + 246, thumbnail.TIMESTAMP_ZONE[0])
        self.assertGreater(700, thumbnail.TIMESTAMP_ZONE[1])
        self.assertIsNone(self.box_for(in_timestamp_zone))

        sliced_at_top = face_at(500, -30, 650, 150)
        self.assertIsNone(self.box_for(sliced_at_top))

        past_right_edge = face_at(950, 150, 1100, 330)
        self.assertGreater(1100 + 246, thumbnail.THUMB_WIDTH)
        self.assertIsNone(self.box_for(past_right_edge))

    def test_small_unsure_and_profile_faces_do_not_count(self):
        self.assertIsNone(self.box_for(face_at(500, 150, 560, 230)))
        self.assertIsNone(self.box_for(face_at(500, 150, 650, 330, score=0.7)))
        self.assertIsNone(self.box_for(face_at(500, 150, 650, 330, nose_x=680)))

    def test_tallest_clear_face_wins(self):
        small = face_at(400, 150, 500, 270)
        large = face_at(560, 120, 760, 360)
        with mock.patch.object(face_detect, "detect_faces", return_value=[small, large]):
            box = thumbnail.hero_face_box(flat((90, 90, 90)))
        self.assertAlmostEqual(box[3] - box[1], 240.0, delta=1.0)

    def test_no_detector_means_no_face(self):
        with mock.patch.object(face_detect, "_get_session", return_value=None):
            self.assertIsNone(thumbnail.hero_face_box(flat((90, 90, 90))))


class ExtractBestFrameFaceTest(unittest.TestCase):

    def extract(self, colors, scores, faces, *, detector=True):
        """Run extract_best_frame over flat frames, with score_frame and the detector stubbed by color."""
        detect = mock.Mock(side_effect=faces_by_color(faces))

        # Frames are written as PNG data so flat colors survive exactly.
        def fake_run(cmd, *args, **kwargs):
            if cmd[0] == "ffprobe":
                return types.SimpleNamespace(returncode=0, stdout="r_frame_rate=30/1\nnb_frames=450\nduration=15.0\n", stderr="")
            for idx, color in enumerate(colors):
                flat(color).save(cmd[-1] % (2 * idx + 1), format="PNG")
                flat(color).save(cmd[-1] % (2 * idx + 2), format="PNG")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        def fake_score(img, neighbor_img=None):
            return scores[img.getpixel((0, 0))]

        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.mp4"
            clip.write_bytes(b"fake")
            with mock.patch.object(thumbnail.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(thumbnail, "score_frame", side_effect=fake_score), \
                 mock.patch.object(face_detect, "detect_faces", detect), \
                 mock.patch.object(face_detect, "available", return_value=detector):
                frame = thumbnail.extract_best_frame(clip)
        return frame.getpixel((0, 0)), detect

    def test_prefers_a_clear_face_frame_over_a_sharper_faceless_frame(self):
        picked, _ = self.extract(
            [SHARP_FACELESS, SOFT_FACE, SOFTER_FACE],
            {SHARP_FACELESS: 300.0, SOFT_FACE: 200.0, SOFTER_FACE: 150.0},
            {SOFT_FACE: [CLEAR_FACE], SOFTER_FACE: [CLEAR_FACE]},
        )
        self.assertEqual(picked, SOFT_FACE)

    def test_equal_portraits_keep_the_best_scored_frame_and_each_frame_is_detected_once(self):
        picked, detect = self.extract(
            [SOFT_FACE, SHARP_FACELESS, SOFTER_FACE],
            {SOFT_FACE: 300.0, SHARP_FACELESS: 250.0, SOFTER_FACE: 280.0},
            {SOFT_FACE: [CLEAR_FACE], SOFTER_FACE: [CLEAR_FACE]},
        )
        self.assertEqual(picked, SOFT_FACE)
        self.assertEqual(detect.call_count, 3)

    def test_keeps_the_best_scored_frame_when_no_frame_shows_a_clear_face(self):
        picked, _ = self.extract(
            [SOFT_FACE, SHARP_FACELESS],
            {SOFT_FACE: 200.0, SHARP_FACELESS: 300.0},
            {SOFT_FACE: [face_at(500, 150, 560, 230)]},
        )
        self.assertEqual(picked, SHARP_FACELESS)

    def test_without_a_detector_the_best_scored_frame_wins(self):
        picked, detect = self.extract(
            [SHARP_FACELESS, SOFT_FACE],
            {SHARP_FACELESS: 300.0, SOFT_FACE: 200.0},
            {SOFT_FACE: [CLEAR_FACE]},
            detector=False,
        )
        self.assertEqual(picked, SHARP_FACELESS)
        detect.assert_not_called()


def row(rank, video_id, views):
    return {"rank": str(rank), "title": f"Song {rank}", "artist": "Artist",
            "url": f"https://www.youtube.com/watch?v={video_id}", "last_views": str(views)}


class HeroSongFaceFallbackTest(unittest.TestCase):

    ROWS = [row(3, "masked00001", 9000), row(1, "facesong001", 8000), row(2, "another0001", 7000)]

    def pick(self, colors, *, rows=None, detector=True, dynamic=False):
        """`colors` maps video IDs to the flat frame color their clip yields."""
        extracted = []

        def find(url, video_id=None, clip_paths=None):
            return f"{video_id}.mp4" if video_id in colors else None

        def extract(path):
            extracted.append(path)
            return flat(colors[path[:-4]])

        faces = faces_by_color({SOFT_FACE: [CLEAR_FACE]})
        with mock.patch.object(thumbnail, "find_local_clip", side_effect=find), \
             mock.patch.object(thumbnail, "extract_best_frame", side_effect=extract), \
             mock.patch.object(face_detect, "detect_faces", side_effect=faces), \
             mock.patch.object(face_detect, "available", return_value=detector), \
             contextlib.redirect_stdout(io.StringIO()):
            hero = thumbnail.resolve_hero(rows or self.ROWS, dynamic=dynamic, allow_remote=False)
        return hero, extracted

    def test_falls_back_to_the_next_song_by_views_with_a_clear_face(self):
        # Flat frames have no face detail, so no song reaches a single focused face and all are read.
        hero, extracted = self.pick({"masked00001": SHARP_FACELESS, "facesong001": SOFT_FACE, "another0001": SOFT_FACE})
        self.assertEqual(hero.song["_video_id"], "facesong001")
        self.assertEqual(hero.reason, "#2 by views, first with a clear face")
        self.assertEqual(extracted, ["masked00001.mp4", "facesong001.mp4", "another0001.mp4"])

    def test_number_one_with_a_clear_face_stays_the_hero(self):
        hero, extracted = self.pick({"masked00001": SOFT_FACE, "facesong001": SOFT_FACE})
        self.assertEqual((hero.song["_video_id"], hero.reason), ("masked00001", "#1"))
        self.assertEqual(extracted, ["masked00001.mp4", "facesong001.mp4"])

    def test_number_one_stays_the_hero_when_no_song_shows_a_clear_face(self):
        hero, _ = self.pick({"masked00001": SHARP_FACELESS, "facesong001": SHARP_FACELESS})
        self.assertEqual((hero.song["_video_id"], hero.reason), ("masked00001", "#1"))

    def test_scan_stops_after_the_song_limit(self):
        rows = [row(r, f"faceless{r:03d}", 10_000 - r) for r in range(1, 8)]
        rows[-1] = row(7, "lateface001", 1)
        colors = {r["url"][-11:]: SHARP_FACELESS for r in rows}
        colors["lateface001"] = SOFT_FACE
        hero, extracted = self.pick(colors, rows=rows)
        self.assertEqual(hero.song["_video_id"], "faceless001")
        self.assertEqual(len(extracted), thumbnail.HERO_FACE_SCAN_SONGS)

    def test_dynamic_order_falls_back_to_the_next_candidate_with_a_clear_face(self):
        colors = {"another0001": SHARP_FACELESS, "masked00001": SHARP_FACELESS, "facesong001": SOFT_FACE}
        hero, _ = self.pick(colors, dynamic=True)
        self.assertEqual((hero.song["_video_id"], hero.reason), ("facesong001", "#1, first with a clear face"))

        faceless = dict(colors, facesong001=SHARP_FACELESS)
        first, _ = self.pick(faceless, dynamic=True)
        self.assertEqual((first.song["_video_id"], first.reason), ("another0001", "newest in Top 25"))

    def test_without_a_detector_only_number_one_is_read(self):
        hero, extracted = self.pick({"masked00001": SHARP_FACELESS, "facesong001": SOFT_FACE}, detector=False)
        self.assertEqual((hero.song["_video_id"], hero.reason), ("masked00001", "#1"))
        self.assertEqual(extracted, ["masked00001.mp4"])


def textured(face_boxes=(), *, background="soft", sharp_faces=None, seed=0, marker=None):
    """
    A 1280 x 720 frame: a soft (blurred) or busy (sharp noise) background with
    sharp noise patches where faces sit. `sharp_faces` lists one flag per box.
    """
    rng = np.random.default_rng(seed)
    noise = Image.fromarray(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
    frame = noise.filter(ImageFilter.GaussianBlur(12)) if background == "soft" else noise
    for index, box in enumerate(face_boxes):
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        patch = Image.fromarray(rng.integers(0, 255, (y1 - y0, x1 - x0, 3), dtype=np.uint8))
        if sharp_faces is not None and not sharp_faces[index]:
            patch = patch.filter(ImageFilter.GaussianBlur(10))
        frame.paste(patch, (x0, y0))
    if marker is not None:
        frame.putpixel((0, 0), marker)
    return frame


SINGLE_BOX = (500, 120, 700, 380)
SINGLE_FACE = face_at(*SINGLE_BOX)
CROWD_BOXES = ((380, 160, 540, 370), (580, 150, 740, 360), (780, 170, 930, 365))
CROWD_FACES = [face_at(*box) for box in CROWD_BOXES]


class HeroPortraitTest(unittest.TestCase):

    def portrait(self, frame, faces):
        with mock.patch.object(face_detect, "detect_faces", return_value=list(faces)):
            return thumbnail.hero_portrait(frame)

    def test_single_sharp_face_on_a_soft_background_is_a_single_focused_portrait(self):
        portrait = self.portrait(textured([SINGLE_BOX]), [SINGLE_FACE])
        self.assertTrue(portrait.single)
        self.assertGreater(portrait.focus_ratio, thumbnail.HERO_FOCUS_RATIO_FULL)
        self.assertGreaterEqual(portrait.face_sharpness, thumbnail.HERO_FACE_MIN_SHARPNESS)

    def test_crowded_frame_with_similar_sharp_faces_is_not_single(self):
        portrait = self.portrait(textured(CROWD_BOXES), CROWD_FACES)
        self.assertIsNotNone(portrait)
        self.assertFalse(portrait.single)
        single = self.portrait(textured([SINGLE_BOX]), [SINGLE_FACE])
        self.assertGreater(single.quality, portrait.quality)

    def test_focus_ratio_prefers_clean_separation_over_busy_clutter(self):
        clean = self.portrait(textured([SINGLE_BOX]), [SINGLE_FACE])
        busy = self.portrait(textured([SINGLE_BOX], background="busy"), [SINGLE_FACE])
        self.assertGreater(clean.focus_ratio, 2 * busy.focus_ratio)
        self.assertLess(busy.focus_ratio, thumbnail.HERO_FOCUS_RATIO_MIN + 0.5)
        self.assertGreater(clean.quality, busy.quality)

    def test_soft_face_is_not_single(self):
        portrait = self.portrait(textured([SINGLE_BOX], sharp_faces=[False]), [SINGLE_FACE])
        self.assertLess(portrait.face_sharpness, thumbnail.HERO_FACE_MIN_SHARPNESS)
        self.assertFalse(portrait.single)

    def test_small_soft_face_behind_stays_single_but_a_sharp_or_cut_off_one_does_not(self):
        behind = (800, 200, 870, 300)
        rival = face_at(*behind)
        soft = self.portrait(textured([SINGLE_BOX, behind], sharp_faces=[True, False]), [SINGLE_FACE, rival])
        self.assertTrue(soft.single)
        sharp = self.portrait(textured([SINGLE_BOX, behind]), [SINGLE_FACE, rival])
        self.assertFalse(sharp.single)

        # Past the right edge of the thumbnail after the +246 panel shift.
        cut = (980, 160, 1080, 300)
        cut_off = self.portrait(textured([SINGLE_BOX, cut], sharp_faces=[True, False]), [SINGLE_FACE, face_at(*cut)])
        self.assertFalse(cut_off.single)

    def test_a_soft_face_behind_lowers_quality_below_the_same_solo_frame(self):
        frame = textured([SINGLE_BOX])
        solo = self.portrait(frame, [SINGLE_FACE])
        main_h = SINGLE_BOX[3] - SINGLE_BOX[1]
        last = solo
        for ratio in (0.31, 0.45, 0.58):
            # The rival area is blurred background, so the rival is soft and only its size differs.
            x0, y0 = 820, 200
            rival = face_at(x0, y0, x0 + 0.8 * ratio * main_h, y0 + ratio * main_h)
            behind = self.portrait(frame, [SINGLE_FACE, rival])
            self.assertTrue(behind.single)
            self.assertAlmostEqual(behind.rival_ratio, ratio, delta=0.01)
            self.assertEqual((behind.focus_ratio, behind.face_sharpness), (solo.focus_ratio, solo.face_sharpness))
            self.assertLess(behind.quality, last.quality)
            last = behind

    def test_focus_ratio_of_a_uniform_texture_stays_near_one_at_any_source_size(self):
        # Faces under HERO_FOCUS_FACE_HEIGHT_PX source pixels on sources that scale up into the thumbnail.
        for size, box in (((1280, 536), (560, 150, 630, 235)), ((480, 360), (200, 80, 250, 140))):
            rng = np.random.default_rng(7)
            texture = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
            frame = texture.filter(ImageFilter.GaussianBlur(1))
            portrait = self.portrait(frame, [face_at(*box)])
            self.assertIsNotNone(portrait, size)
            self.assertGreaterEqual(portrait.box[3] - portrait.box[1], thumbnail.HERO_FACE_MIN_HEIGHT_PX)
            self.assertAlmostEqual(portrait.focus_ratio, 1.0, delta=0.1, msg=size)

    def test_unsure_detections_are_not_rivals(self):
        behind = (780, 150, 940, 360)
        portrait = self.portrait(textured([SINGLE_BOX, behind]), [SINGLE_FACE, face_at(*behind, score=0.6)])
        self.assertTrue(portrait.single)
        self.assertEqual(portrait.rival_ratio, 0.0)

    def test_a_frame_from_extract_best_frame_is_not_detected_again(self):
        frame = textured([SINGLE_BOX])
        frame.info[thumbnail._PORTRAIT_INFO_KEY] = None
        with mock.patch.object(face_detect, "detect_faces", side_effect=AssertionError("detected twice")):
            self.assertIsNone(thumbnail.hero_portrait(frame))


class SingleFocusedFramePickTest(unittest.TestCase):

    def test_single_focused_face_beats_a_crowded_frame_with_a_higher_frame_score(self):
        single_mark, crowd_mark = (1, 2, 3), (4, 5, 6)
        frames = [
            textured(CROWD_BOXES, seed=1, marker=crowd_mark),
            textured([SINGLE_BOX], seed=2, marker=single_mark),
        ]
        faces = {crowd_mark: CROWD_FACES, single_mark: [SINGLE_FACE]}
        scores = {crowd_mark: 320.0, single_mark: 150.0}

        def fake_run(cmd, *args, **kwargs):
            if cmd[0] == "ffprobe":
                return types.SimpleNamespace(returncode=0, stdout="r_frame_rate=30/1\nnb_frames=450\nduration=15.0\n", stderr="")
            for idx, frame in enumerate(frames):
                frame.save(cmd[-1] % (2 * idx + 1), format="PNG")
                frame.save(cmd[-1] % (2 * idx + 2), format="PNG")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.mp4"
            clip.write_bytes(b"fake")
            with mock.patch.object(thumbnail.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(thumbnail, "score_frame", side_effect=lambda img, neighbor_img=None: scores[img.getpixel((0, 0))]), \
                 mock.patch.object(face_detect, "detect_faces", side_effect=lambda img: list(faces.get(img.getpixel((0, 0)), []))), \
                 mock.patch.object(face_detect, "available", return_value=True):
                picked = thumbnail.extract_best_frame(clip)
        self.assertEqual(picked.getpixel((0, 0)), single_mark)
        self.assertTrue(picked.info[thumbnail._PORTRAIT_INFO_KEY].single)


class SingleFocusedSongFallbackTest(unittest.TestCase):

    ROWS = [row(1, "crowded0001", 9000), row(2, "faceless001", 8000), row(3, "solo0000001", 7000), row(4, "solo0000002", 6000)]

    def pick(self, frames):
        """`frames` maps video IDs to the textured frame their clip yields."""
        extracted = []

        def find(url, video_id=None, clip_paths=None):
            return f"{video_id}.mp4" if video_id in frames else None

        def extract(path):
            extracted.append(path)
            return frames[path[:-4]].copy()

        faces = {(1, 1, 1): CROWD_FACES, (3, 3, 3): [SINGLE_FACE]}
        with mock.patch.object(thumbnail, "find_local_clip", side_effect=find), \
             mock.patch.object(thumbnail, "extract_best_frame", side_effect=extract), \
             mock.patch.object(face_detect, "detect_faces", side_effect=lambda img: list(faces.get(img.getpixel((0, 0)), []))), \
             mock.patch.object(face_detect, "available", return_value=True), \
             contextlib.redirect_stdout(io.StringIO()):
            hero = thumbnail.resolve_hero(self.ROWS, allow_remote=False)
        return hero, extracted

    def test_falls_back_past_crowded_and_faceless_songs_to_the_first_single_focused_face(self):
        hero, extracted = self.pick({
            "crowded0001": textured(CROWD_BOXES, marker=(1, 1, 1)),
            "faceless001": textured(marker=(2, 2, 2)),
            "solo0000001": textured([SINGLE_BOX], marker=(3, 3, 3)),
            "solo0000002": textured([SINGLE_BOX], marker=(3, 3, 3)),
        })
        self.assertEqual((hero.song["_video_id"], hero.reason), ("solo0000001", "#3 by views, first with a single focused face"))
        self.assertEqual(extracted, ["crowded0001.mp4", "faceless001.mp4", "solo0000001.mp4"])

    def test_crowded_song_stays_the_hero_when_no_song_shows_a_single_focused_face(self):
        hero, _ = self.pick({
            "crowded0001": textured(CROWD_BOXES, marker=(1, 1, 1)),
            "faceless001": textured(marker=(2, 2, 2)),
            "solo0000001": textured([SINGLE_BOX], sharp_faces=[False], marker=(3, 3, 3)),
        })
        self.assertEqual((hero.song["_video_id"], hero.reason), ("crowded0001", "#1"))


class _FakeSession:
    """Returns YuNet-shaped outputs with one confident anchor at stride 16, row 5, column 7."""

    def run(self, names, feeds):
        self.blob = feeds["input"]
        out = {}
        for stride in face_detect.STRIDES:
            cells = (face_detect.INPUT_SIZE // stride) ** 2
            out[f"cls_{stride}"] = np.zeros((1, cells, 1), np.float32)
            out[f"obj_{stride}"] = np.zeros((1, cells, 1), np.float32)
            out[f"bbox_{stride}"] = np.zeros((1, cells, 4), np.float32)
            out[f"kps_{stride}"] = np.zeros((1, cells, 10), np.float32)
        idx = 5 * (face_detect.INPUT_SIZE // 16) + 7
        out["cls_16"][0, idx, 0] = 0.81
        out["obj_16"][0, idx, 0] = 1.0
        out["bbox_16"][0, idx] = (0.5, 0.25, np.log(4.0), np.log(5.0))
        out["kps_16"][0, idx] = (0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 1.0, 1.0)
        return [out[name] for name in names]


class FaceDetectTest(unittest.TestCase):

    def test_decodes_yunet_anchors_into_source_pixels(self):
        session = _FakeSession()
        with mock.patch.object(face_detect, "_get_session", return_value=session):
            faces = face_detect.detect_faces(flat((10, 20, 30), size=(1280, 720)))
        self.assertEqual(len(faces), 1)
        face = faces[0]
        self.assertAlmostEqual(face.score, 0.9, places=5)
        # cx = (7 + 0.5) * 16 = 120, cy = (5 + 0.25) * 16 = 84, w = 64, h = 80 in the 640 input; source is 2x.
        np.testing.assert_allclose(face.box, (176.0, 88.0, 304.0, 248.0), atol=1e-3)
        np.testing.assert_allclose(face.landmarks[0], (224.0, 160.0), atol=1e-3)
        np.testing.assert_allclose(face.landmarks[2], (240.0, 176.0), atol=1e-3)
        # BGR channel order, raw values, image in the top-left and zero padding below.
        self.assertEqual(session.blob.shape, (1, 3, 640, 640))
        np.testing.assert_allclose(session.blob[0, :, 0, 0], (30.0, 20.0, 10.0))
        self.assertEqual(float(session.blob[0, :, 400:, :].max()), 0.0)

    def test_overlapping_detections_merge(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
        keep = face_detect._nms(boxes, np.array([0.8, 0.9, 0.7], np.float32), 0.3)
        self.assertEqual(keep, [1, 2])

    def test_unavailable_detector_returns_none(self):
        with mock.patch.object(face_detect, "_get_session", return_value=None):
            self.assertIsNone(face_detect.detect_faces(flat((0, 0, 0))))

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime"), "onnxruntime is not installed")
    def test_bundled_model_loads_and_finds_no_face_in_a_flat_frame(self):
        self.assertTrue(face_detect.MODEL_PATH.is_file())
        self.assertEqual(face_detect.detect_faces(flat((128, 128, 128))), [])


if __name__ == "__main__":
    unittest.main()
