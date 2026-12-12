"""
Offline face detection for thumbnail hero frames with the bundled YuNet model
(assets/models/face_detection_yunet_2023mar.onnx, MIT) on onnxruntime.

`detect_faces` returns None when onnxruntime or the model file is missing, so
callers can keep their face-blind behavior.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from PIL import Image

from shared import config

MODEL_PATH = config.ASSETS_DIR / "models" / "face_detection_yunet_2023mar.onnx"
INPUT_SIZE = 640
STRIDES = (8, 16, 32)
SCORE_THRESHOLD = 0.5
NMS_IOU_THRESHOLD = 0.3

_session = None
_session_failed = False
_session_lock = threading.Lock()


@dataclass(frozen=True)
class Face:
    """One detected face in source image pixels."""

    box: tuple[float, float, float, float]
    score: float
    # Right eye, left eye, nose tip, right mouth corner, left mouth corner (subject's sides).
    landmarks: tuple[tuple[float, float], ...]


def _get_session():
    global _session, _session_failed
    with _session_lock:
        if _session is not None or _session_failed:
            return _session
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            _session = ort.InferenceSession(
                str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            _session_failed = True
            print(f"WARNING - Face detector unavailable, thumbnail frames are picked without it: {exc}")
        return _session


def available() -> bool:
    return _get_session() is not None


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx0 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy0 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx1 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy1 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx1 - xx0, 0.0, None) * np.clip(yy1 - yy0, 0.0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-6)
        order = rest[iou <= iou_threshold]
    return keep


def detect_faces(img: Image.Image) -> list[Face] | None:
    """
    Detect faces in `img`, highest score first. Returns None when the detector
    is unavailable.
    """
    session = _get_session()
    if session is None:
        return None

    # The model input is a fixed 640 x 640 BGR blob with raw 0..255 values,
    # so the frame is scaled to fit and zero-padded on the right and bottom.
    rgb = img.convert("RGB")
    scale = INPUT_SIZE / max(rgb.width, rgb.height)
    fit_w = max(1, int(round(rgb.width * scale)))
    fit_h = max(1, int(round(rgb.height * scale)))
    fitted = np.asarray(rgb.resize((fit_w, fit_h), Image.Resampling.BILINEAR), dtype=np.float32)
    blob = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    blob[0, :, :fit_h, :fit_w] = fitted[:, :, ::-1].transpose(2, 0, 1)

    names = [f"{kind}_{s}" for kind in ("cls", "obj", "bbox", "kps") for s in STRIDES]
    outputs = dict(zip(names, session.run(names, {"input": blob})))

    boxes, scores, marks = [], [], []
    for stride in STRIDES:
        cols = INPUT_SIZE // stride
        cls = np.clip(outputs[f"cls_{stride}"][0, :, 0], 0.0, 1.0)
        obj = np.clip(outputs[f"obj_{stride}"][0, :, 0], 0.0, 1.0)
        score = np.sqrt(cls * obj)
        idx = np.flatnonzero(score >= SCORE_THRESHOLD)
        if not idx.size:
            continue
        r = (idx // cols).astype(np.float32)
        c = (idx % cols).astype(np.float32)
        bbox = outputs[f"bbox_{stride}"][0, idx]
        kps = outputs[f"kps_{stride}"][0, idx]
        cx = (c + bbox[:, 0]) * stride
        cy = (r + bbox[:, 1]) * stride
        w = np.exp(bbox[:, 2]) * stride
        h = np.exp(bbox[:, 3]) * stride
        boxes.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1))
        scores.append(score[idx])
        kx = (kps[:, 0::2] + c[:, None]) * stride
        ky = (kps[:, 1::2] + r[:, None]) * stride
        marks.append(np.stack([kx, ky], axis=2))
    if not boxes:
        return []

    all_boxes = np.concatenate(boxes) / scale
    all_scores = np.concatenate(scores)
    all_marks = np.concatenate(marks) / scale
    faces = []
    for i in _nms(all_boxes, all_scores, NMS_IOU_THRESHOLD):
        faces.append(Face(
            box=tuple(float(v) for v in all_boxes[i]),
            score=float(all_scores[i]),
            landmarks=tuple((float(x), float(y)) for x, y in all_marks[i]),
        ))
    return faces
