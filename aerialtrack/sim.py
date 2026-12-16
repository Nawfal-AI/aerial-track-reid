"""Synthetic aerial style scenario used for tests and the offline demo.

People move across a scene and repeatedly pass behind a wide occluder. Each person has a
distinct two colour appearance. Detections are noisy: jitter, misses, low score boxes and
false positives. The occluded stretch is longer than the tracker buffer, so a plain
ByteTrack baseline must create a new id after each occlusion, which is exactly the
failure that appearance based identity recovery is meant to repair.

This is a controlled sanity check of the logic, not a benchmark of real world performance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

PALETTE = [
    ((220, 40, 40), (40, 40, 200)),
    ((40, 200, 60), (230, 200, 40)),
    ((30, 60, 220), (240, 240, 240)),
    ((200, 40, 200), (30, 30, 30)),
    ((240, 140, 20), (20, 190, 200)),
    ((120, 80, 30), (230, 120, 170)),
    ((20, 120, 120), (200, 200, 60)),
    ((160, 160, 250), (90, 10, 10)),
]


@dataclass
class SimConfig:
    width: int = 640
    height: int = 480
    frames: int = 400
    n_objects: int = 5
    seed: int = 0
    occluder_x: Tuple[int, int] = (250, 400)
    miss_prob: float = 0.05
    low_score_prob: float = 0.10
    fp_per_frame: float = 0.3
    jitter_px: float = 1.5


class Scenario:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self.rng = rng
        n = min(cfg.n_objects, len(PALETTE))
        w = rng.integers(26, 38, n)
        h = rng.integers(56, 76, n)
        pos = np.stack([rng.uniform(30, cfg.width - 60, n), rng.uniform(40, cfg.height - 100, n)], 1)
        speed = rng.uniform(1.5, 3.0, n)
        direction = rng.choice([-1.0, 1.0], n)
        vel = np.stack([direction * speed, rng.uniform(-0.3, 0.3, n)], 1)
        self.sizes = np.stack([w, h], 1)
        self.colors = PALETTE[:n]
        self.track: List[np.ndarray] = []  # per frame (n, 4) boxes xyxy
        for _ in range(cfg.frames):
            pos = pos + vel
            for k in range(n):
                if pos[k, 0] < 5 or pos[k, 0] + w[k] > cfg.width - 5:
                    vel[k, 0] *= -1
                if pos[k, 1] < 10 or pos[k, 1] + h[k] > cfg.height - 10:
                    vel[k, 1] *= -1
            self.track.append(np.concatenate([pos, pos + self.sizes], axis=1).copy())
        self.background = rng.integers(90, 130, (cfg.height, cfg.width, 3), dtype=np.uint8)

        # visibility: an object is hidden when its centre lies inside the occluder band
        ox1, ox2 = cfg.occluder_x
        self.visible: List[np.ndarray] = []
        for boxes in self.track:
            cx = (boxes[:, 0] + boxes[:, 2]) / 2
            self.visible.append(~((cx > ox1) & (cx < ox2)))

        # detections
        self.dets: List[np.ndarray] = []
        self.det_gt_ids: List[np.ndarray] = []
        for t in range(cfg.frames):
            rows, ids = [], []
            for k in range(n):
                if not self.visible[t][k] or rng.random() < cfg.miss_prob:
                    continue
                b = self.track[t][k] + rng.normal(0, cfg.jitter_px, 4)
                score = rng.uniform(0.15, 0.4) if rng.random() < cfg.low_score_prob else rng.uniform(0.65, 0.95)
                rows.append([*b, score, 0])
                ids.append(k + 1)
            for _ in range(rng.poisson(cfg.fp_per_frame)):
                x, y = rng.uniform(10, cfg.width - 60), rng.uniform(10, cfg.height - 90)
                rows.append([x, y, x + rng.uniform(20, 40), y + rng.uniform(40, 70), rng.uniform(0.2, 0.55), 0])
                ids.append(0)
            self.dets.append(np.array(rows, dtype=np.float64).reshape(-1, 6))
            self.det_gt_ids.append(np.array(ids, dtype=int))

    def render(self, t: int) -> np.ndarray:
        cfg = self.cfg
        img = self.background.copy()
        for k, b in enumerate(self.track[t]):
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, cfg.width), min(y2, cfg.height)
            ym = (y1 + y2) // 2
            top, bottom = self.colors[k]
            img[y1:ym, x1:x2] = top
            img[ym:y2, x1:x2] = bottom
        ox1, ox2 = cfg.occluder_x
        img[:, ox1:ox2] = (70, 70, 70)
        return img

    def frames(self):
        for t in range(self.cfg.frames):
            yield self.render(t)

    def gt_rows(self):
        rows = []
        for t in range(self.cfg.frames):
            for k in range(len(self.colors)):
                if self.visible[t][k]:
                    rows.append((t + 1, k + 1, *self.track[t][k]))
        return rows


class SimDetector:
    """Replays the scenario detections. Ignores the image content."""

    def __init__(self, scenario: Scenario):
        self.s = scenario

    def detect(self, frame, frame_idx: int) -> np.ndarray:
        return self.s.dets[frame_idx]
