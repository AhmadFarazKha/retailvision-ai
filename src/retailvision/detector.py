"""Person detector: YOLO-family ONNX model via ONNX Runtime (CPU-friendly).

The default weights (downloaded by scripts/download_model.py, never committed)
are a YOLOv8s model whose Person class is used here. Any YOLO ONNX export with
output (1, 4 + num_classes, anchors) and no in-graph NMS can be swapped in by
setting model_path + person_class_id in config — e.g. a COCO YOLO11n export
(person = class 0) for a pure retail deployment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def center(self) -> tuple:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def foot(self) -> tuple:
        """Bottom-center point — where the person stands on the floor plane."""
        return ((self.x1 + self.x2) / 2, self.y2)

    def to_dict(self) -> dict:
        return {"bbox_xyxy": [round(v, 1) for v in (self.x1, self.y1, self.x2, self.y2)],
                "confidence": round(self.confidence, 3)}


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def decode_persons(output, image_w: int, image_h: int, person_class_id: int = 0,
                   conf_threshold: float = 0.35, iou_threshold: float = 0.45,
                   input_size: int = 640) -> list:
    """Decode letterboxed YOLO output into person detections (image coords)."""
    preds = np.asarray(output)[0].T  # (anchors, 4 + classes)
    scores = preds[:, 4 + person_class_id]
    mask = scores >= conf_threshold
    preds, scores = preds[mask], scores[mask]
    if len(preds) == 0:
        return []
    scale = min(input_size / image_w, input_size / image_h)
    pad_x = (input_size - image_w * scale) / 2
    pad_y = (input_size - image_h * scale) / 2
    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([(cx - w / 2 - pad_x) / scale, (cy - h / 2 - pad_y) / scale,
                      (cx + w / 2 - pad_x) / scale, (cy + h / 2 - pad_y) / scale], axis=1)
    order = scores.argsort()[::-1]
    kept = []
    for idx in order:
        if all(_iou(boxes[idx], boxes[k]) < iou_threshold for k in kept):
            kept.append(idx)
    return [Detection(float(np.clip(boxes[i][0], 0, image_w)),
                      float(np.clip(boxes[i][1], 0, image_h)),
                      float(np.clip(boxes[i][2], 0, image_w)),
                      float(np.clip(boxes[i][3], 0, image_h)),
                      float(scores[i])) for i in kept]


class PersonDetector:
    def __init__(self, model_path: str, person_class_id: int = 0,
                 conf_threshold: float = 0.35, input_size: int = 640, threads: int = 4):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(model_path, opts,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.person_class_id = person_class_id
        self.conf_threshold = conf_threshold
        self.input_size = input_size

    def detect(self, image_bgr) -> list:
        import cv2
        h, w = image_bgr.shape[:2]
        scale = min(self.input_size / w, self.input_size / h)
        resized = cv2.resize(image_bgr, (round(w * scale), round(h * scale)))
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        y0 = (self.input_size - resized.shape[0]) // 2
        x0 = (self.input_size - resized.shape[1]) // 2
        canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self.session.run(None, {self.input_name: blob})[0]
        return decode_persons(output, w, h, self.person_class_id,
                              self.conf_threshold, input_size=self.input_size)
