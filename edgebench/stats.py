"""Latency statistics."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def latency_stats(values_ms: Sequence[float]) -> Dict[str, float]:
    v = np.asarray(values_ms, dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std()),
        "min": float(v.min()),
        "p50": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
        "p95": float(np.percentile(v, 95)),
        "p99": float(np.percentile(v, 99)),
        "max": float(v.max()),
    }


def fps_from_ms(ms: float) -> float:
    return 1000.0 / ms if ms > 0 else float("inf")
