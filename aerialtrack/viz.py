"""Draw tracked boxes and ids onto frames and write an mp4."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np


def _color(i: int):
    rng = np.random.default_rng(i * 9973 + 17)
    return tuple(int(v) for v in rng.integers(60, 255, 3))


def render_video(frames: Iterable[np.ndarray], rows: Sequence, out_path: str, fps: float = 30.0) -> None:
    import cv2

    by_frame = defaultdict(list)
    for r in rows:
        by_frame[r[0]].append(r)
    writer = None
    for idx, frame in enumerate(frames, start=1):
        img = frame.copy()
        for _f, gid, x1, y1, x2, y2, _s, _c in by_frame.get(idx, []):
            col = _color(int(gid))
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(img, f"id {gid}", (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(img)
    if writer is not None:
        writer.release()
