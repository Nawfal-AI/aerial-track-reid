"""Glue: frames -> detector -> embedder -> tracker -> re-ID linker -> rows."""
from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import Config
from .reid import ReIDLinker
from .tracker import ByteTracker

# (frame, id, x1, y1, x2, y2, score, cls); frames are 1-based like MOTChallenge
Row = Tuple[int, int, float, float, float, float, float, int]


def run_pipeline(frames: Iterable[np.ndarray], detector, embedder, cfg: Config, preprocess: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Tuple[List[Row], Optional[ReIDLinker]]:
    tracker = ByteTracker(cfg.tracker)
    need_feats = embedder is not None and (cfg.tracker.with_reid or cfg.reid.enabled)
    linker = ReIDLinker(cfg.reid, embedder.dim) if (need_feats and cfg.reid.enabled) else None
    keep = set(cfg.classes)
    rows: List[Row] = []
    for idx, frame in enumerate(frames):
        if preprocess is not None:
            frame = preprocess(frame)
        dets = np.asarray(detector.detect(frame, idx), dtype=np.float64).reshape(-1, 6)
        if keep:
            dets = dets[[int(c) in keep for c in dets[:, 5]]] if len(dets) else dets
        feats = embedder.embed(frame, dets[:, :4]) if (need_feats and len(dets)) else None
        if need_feats and len(dets) == 0:
            feats = np.zeros((0, embedder.dim))
        tracks = tracker.update(dets[:, :5], feats, dets[:, 5])
        ids = linker.update(idx + 1, tracks) if linker is not None else {t.track_id: t.track_id for t in tracks}
        frame_rows = {}
        for t in tracks:
            if t.track_id not in ids:
                continue
            x1, y1, x2, y2 = t.xyxy
            row = (idx + 1, ids[t.track_id], float(x1), float(y1), float(x2), float(y2), t.score, t.cls)
            old = frame_rows.get(row[1])
            if old is None:
                frame_rows[row[1]] = row
            else:
                # Safety net: an identity may appear once per frame. Keep the higher score and count the drop.
                if linker is not None:
                    linker.duplicate_rows_dropped += 1
                if row[6] > old[6]:
                    frame_rows[row[1]] = row
        rows.extend(frame_rows.values())
    return rows, linker


def to_eval_rows(rows: Sequence[Row]):
    return [(f, i, x1, y1, x2, y2) for f, i, x1, y1, x2, y2, _s, _c in rows]


def write_mot_txt(rows: Sequence[Row], path: str) -> None:
    """MOTChallenge format: frame,id,left,top,width,height,conf,class,-1,-1"""
    with open(path, "w", encoding="utf-8") as f:
        for fr, i, x1, y1, x2, y2, s, c in rows:
            f.write(f"{fr},{i},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{s:.4f},{c},-1,-1\n")
