"""Detector back ends. All return an (N, 6) array: x1, y1, x2, y2, score, class_id."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .boxes import nms


class UltralyticsDetector:
    """Wraps an Ultralytics YOLO model (.pt or .onnx). Ultralytics is AGPL-3.0 licensed."""

    def __init__(self, weights: str, imgsz: int = 1280, conf: float = 0.1, iou: float = 0.6, device: Optional[str] = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise ImportError("Install the detect extra: pip install -e '.[detect]'") from e
        self.model = YOLO(weights)
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, verbose=False)
        if device:
            self.kw["device"] = device

    def detect(self, frame: np.ndarray, frame_idx: int = 0) -> np.ndarray:
        r = self.model.predict(frame, **self.kw)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 6))
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()[:, None]
        cls = r.boxes.cls.cpu().numpy()[:, None]
        return np.concatenate([xyxy, conf, cls], axis=1)


def letterbox(img: np.ndarray, size: int, color: int = 114) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    import cv2

    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (size - nw) / 2.0, (size - nh) / 2.0
    top, left = int(round(pad_h - 0.1)), int(round(pad_w - 0.1))
    out = np.full((size, size, 3), color, dtype=np.uint8)
    out[top : top + nh, left : left + nw] = resized
    return out, r, (float(left), float(top))


def decode_yolov8(
    output: np.ndarray, ratio: float, pad: Tuple[float, float], conf: float, iou: float, shape: Tuple[int, int]
) -> np.ndarray:
    """Decode a YOLOv8 head output of shape (1, 4 + num_classes, num_anchors) into boxes in image coordinates."""
    pred = output[0].T  # (num_anchors, 4 + nc)
    boxes_cxcywh, cls_scores = pred[:, :4], pred[:, 4:]
    scores = cls_scores.max(axis=1)
    keep = scores >= conf
    boxes_cxcywh, scores, cls_ids = boxes_cxcywh[keep], scores[keep], cls_scores[keep].argmax(axis=1)
    if len(scores) == 0:
        return np.zeros((0, 6))
    xyxy = np.empty_like(boxes_cxcywh)
    xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
    xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
    xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
    xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad[0]) / ratio
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad[1]) / ratio
    H, W = shape
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, W)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, H)
    # class aware NMS through a coordinate offset
    offset = cls_ids[:, None].astype(np.float64) * 10000.0
    kept = nms(xyxy + offset, scores, iou)
    return np.concatenate([xyxy[kept], scores[kept, None], cls_ids[kept, None]], axis=1)


class OnnxDetector:
    """ONNX Runtime detector for an Ultralytics YOLOv8 export (output shape (1, 4 + nc, N))."""

    def __init__(self, model_path: str, imgsz: int = 1280, conf: float = 0.1, iou: float = 0.6, providers: Optional[Sequence[str]] = None):
        import onnxruntime as ort

        self.session = ort.InferenceSession(model_path, providers=list(providers or ["CPUExecutionProvider"]))
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz, self.conf, self.iou = imgsz, conf, iou

    def detect(self, frame: np.ndarray, frame_idx: int = 0) -> np.ndarray:
        img, ratio, pad = letterbox(frame, self.imgsz)
        blob = img[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(blob)})[0]
        return decode_yolov8(out, ratio, pad, self.conf, self.iou, frame.shape[:2])


def build_detector(cfg: Dict):
    kind = (cfg or {}).get("type", "ultralytics")
    if kind == "ultralytics":
        return UltralyticsDetector(cfg["weights"], cfg.get("imgsz", 1280), cfg.get("conf", 0.1), cfg.get("iou", 0.6), cfg.get("device"))
    if kind == "onnx":
        return OnnxDetector(cfg["model"], cfg.get("imgsz", 1280), cfg.get("conf", 0.1), cfg.get("iou", 0.6), cfg.get("providers"))
    raise ValueError(f"Unknown detector type: {kind}")
