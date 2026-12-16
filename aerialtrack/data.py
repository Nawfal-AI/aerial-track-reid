"""Dataset readers: VisDrone-MOT sequences and Market-1501 style re-ID folders."""
from __future__ import annotations

import os
import re
from typing import Iterator, List, Sequence, Tuple

import numpy as np

# VisDrone category ids as used in the annotation files
VISDRONE_CLASSES = {
    0: "ignored", 1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
    6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor", 11: "others",
}
PERSON_CLASSES = (1, 2)
VEHICLE_CLASSES = (4, 5, 6, 9)

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def list_frames(folder: str) -> List[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))


def iter_frames(source: str) -> Iterator[np.ndarray]:
    """Yield BGR frames from an image folder or a video file."""
    import cv2

    if os.path.isdir(source):
        for p in list_frames(source):
            img = cv2.imread(p)
            if img is None:
                raise IOError(f"Cannot read image {p}")
            yield img
        return
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video {source}")
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield img
    finally:
        cap.release()


def load_visdrone_mot_gt(path: str, classes: Sequence[int] = PERSON_CLASSES) -> List[Tuple[int, int, float, float, float, float]]:
    """Read a VisDrone-MOT annotation file.

    Columns: frame, target_id, left, top, width, height, score, category, truncation, occlusion.
    Rows with score 0 are flagged as ignored by the dataset and are dropped, as are other categories.
    Returns (frame, id, x1, y1, x2, y2).
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 8:
                continue
            fr, tid = int(float(p[0])), int(float(p[1]))
            x, y, w, h = (float(v) for v in p[2:6])
            score, cat = float(p[6]), int(float(p[7]))
            if cat not in classes or score == 0:
                continue
            rows.append((fr, tid, x, y, x + w, y + h))
    return rows


_MARKET = re.compile(r"^(-?\d+)_c(\d+)")


def load_reid_folder(folder: str) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Read a Market-1501 style folder where names look like 0007_c2s1_000451_00.jpg.

    Returns (paths, person ids, camera ids). Junk images with id -1 are dropped.
    """
    paths, pids, cams = [], [], []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(IMG_EXT):
            continue
        m = _MARKET.match(name)
        if not m:
            continue
        pid, cam = int(m.group(1)), int(m.group(2))
        if pid < 0:
            continue
        paths.append(os.path.join(folder, name))
        pids.append(pid)
        cams.append(cam)
    return paths, np.array(pids), np.array(cams)


# Class ids of a detector trained with the Ultralytics VisDrone.yaml (0-based, 10 classes)
DET_PERSON_IDS = (0, 1)
DET_VEHICLE_IDS = (3, 4, 5, 8)
