"""Reference preprocessing: letterbox, BGR to RGB, scale to 0..1, HWC to CHW.

This is the exact transform that the CUDA kernel in cuda/ reimplements.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from aerialtrack.detector import letterbox


def preprocess(frame_bgr: np.ndarray, size: int) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    img, ratio, pad = letterbox(frame_bgr, size)
    blob = img[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(blob), ratio, pad
