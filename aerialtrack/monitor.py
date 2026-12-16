"""Drift monitoring for a deployed perception system.

A detector trained in summer daylight meets autumn dusk. Nothing crashes. The numbers just get worse and
nobody notices without labels. Monitoring therefore uses signals that need no labels:

  brightness, contrast, sharpness of the incoming frames (input drift)
  detection confidence and the number of detections per frame (output drift)
  the distance of embeddings to a reference centroid (representation drift)

Each is compared with a reference window recorded when the model was validated, using two standard
tests: the population stability index (PSI) and the two sample Kolmogorov Smirnov test. The usual PSI
reading is below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 a large shift.

Drift is a reason to look, not proof that accuracy fell. The report says which signals moved, and the
retraining trigger in cycle.py turns that into an action together with labeling capacity.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence

import numpy as np


def psi(reference: Sequence[float], current: Sequence[float], bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index with bin edges taken from the reference quantiles."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("empty sample")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                       # nearly constant reference
        edges = np.array([ref.min() - 1e-6, ref.mean(), ref.max() + 1e-6])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / ref.size
    c = np.histogram(cur, edges)[0] / cur.size
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def ks_test(reference: Sequence[float], current: Sequence[float]):
    from scipy.stats import ks_2samp

    r = ks_2samp(reference, current)
    return float(r.statistic), float(r.pvalue)


def frame_stats(frame: np.ndarray, det_scores: Optional[Sequence[float]] = None) -> Dict[str, float]:
    import cv2

    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    s = {"brightness": float(g.mean()), "contrast": float(g.std()), "sharpness": float(cv2.Laplacian(g, cv2.CV_64F).var())}
    if det_scores is not None:
        ds = np.asarray(det_scores, dtype=np.float64)
        s["n_detections"] = float(len(ds))
        s["mean_confidence"] = float(ds.mean()) if len(ds) else 0.0
    return s


def centroid_distances(embeddings: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    """Cosine distance of each embedding to a reference centroid."""
    e = np.asarray(embeddings, dtype=np.float64)
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    c = np.asarray(centroid, dtype=np.float64)
    c = c / max(np.linalg.norm(c), 1e-12)
    return 1.0 - e @ c


@dataclass
class DriftThresholds:
    psi_moderate: float = 0.10
    psi_major: float = 0.25
    ks_pvalue: float = 0.01
    ks_min_stat: float = 0.15      # a tiny shift with a huge sample is significant but irrelevant
    min_rel_change: float = 0.10   # the mean must also move by this fraction, which stops PSI from firing on
                                   # signals whose reference is almost constant (quantile bins become hair thin)


@dataclass
class DriftMonitor:
    reference: Dict[str, np.ndarray]
    thresholds: DriftThresholds = field(default_factory=DriftThresholds)

    def report(self, current: Dict[str, Sequence[float]]) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        t = self.thresholds
        for name, ref in self.reference.items():
            if name not in current or len(current[name]) < 2:
                continue
            p = psi(ref, current[name])
            stat, pv = ks_test(ref, current[name])
            level = "major" if p >= t.psi_major else "moderate" if p >= t.psi_moderate else "stable"
            ks_flag = pv < t.ks_pvalue and stat >= t.ks_min_stat
            ref_mean, cur_mean = float(np.mean(ref)), float(np.mean(current[name]))
            rel = abs(cur_mean - ref_mean) / max(abs(ref_mean), 1e-9)
            moved = rel >= t.min_rel_change
            out[name] = {"psi": p, "ks_stat": stat, "ks_pvalue": pv, "level": level, "ks_flag": bool(ks_flag), "rel_change": rel,
                         "drift": bool(moved and (level == "major" or (level == "moderate" and ks_flag)))}
        return out

    @staticmethod
    def drifted(report: Dict[str, Dict[str, float]]) -> List[str]:
        return [k for k, v in report.items() if v["drift"]]


class StreamingMonitor:
    """Keeps the last `window` values of each signal and checks them every `check_every` frames."""

    def __init__(self, monitor: DriftMonitor, window: int = 300, check_every: int = 50):
        self.m, self.window, self.check_every = monitor, window, check_every
        self.buf: Dict[str, Deque[float]] = {k: deque(maxlen=window) for k in monitor.reference}
        self.n = 0
        self.alerts: List[Dict] = []

    def add(self, stats: Dict[str, float]) -> Optional[Dict]:
        for k in self.buf:
            if k in stats:
                self.buf[k].append(stats[k])
        self.n += 1
        if self.n % self.check_every == 0 and self.n >= self.window:
            rep = self.m.report({k: list(v) for k, v in self.buf.items()})
            bad = self.m.drifted(rep)
            if bad:
                alert = {"frame": self.n, "signals": bad, "psi": {k: rep[k]["psi"] for k in bad}}
                self.alerts.append(alert)
                return alert
        return None
