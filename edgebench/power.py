"""Power measurement during a benchmark run.

Backends:
  tegrastats   Jetson. Parses the milliwatt rails that tegrastats prints. Rail names differ between
               modules, so every rail is reported; total_w uses VDD_IN when present, otherwise the
               sum of all rails with a note, because a sum can double count.
  nvidia-smi   Desktop or server NVIDIA GPU board power (GPU only, not the whole system).
  none         No measurement.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from typing import Dict, List, Optional

import numpy as np

_RAIL = re.compile(r"([A-Za-z0-9_]+) (\d+)mW/(\d+)mW")


def parse_tegrastats_line(line: str) -> Dict[str, float]:
    """Return {rail: instantaneous watts} for one tegrastats line."""
    return {name: int(inst) / 1000.0 for name, inst, _avg in _RAIL.findall(line)}


def total_from_rails(rails: Dict[str, float]) -> Optional[float]:
    if not rails:
        return None
    if "VDD_IN" in rails:
        return rails["VDD_IN"]
    return float(sum(rails.values()))


class PowerMonitor:
    def __init__(self, backend: str = "auto", interval_s: float = 0.2):
        if backend == "auto":
            backend = "tegrastats" if shutil.which("tegrastats") else ("nvidia-smi" if shutil.which("nvidia-smi") else "none")
        if backend not in ("tegrastats", "nvidia-smi", "none"):
            raise ValueError(f"Unknown power backend {backend}")
        self.backend = backend
        self.interval = interval_s
        self._samples: List[float] = []
        self._rails: Dict[str, List[float]] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._t0 = self._t1 = 0.0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def start(self) -> None:
        self._t0 = time.perf_counter()
        if self.backend == "none":
            return
        self._stop.clear()
        target = self._poll_tegrastats if self.backend == "tegrastats" else self._poll_smi
        self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._t1 = time.perf_counter()
        self._stop.set()
        if self._proc is not None:
            self._proc.terminate()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _poll_tegrastats(self) -> None:
        ms = max(int(self.interval * 1000), 100)
        self._proc = subprocess.Popen(["tegrastats", "--interval", str(ms)], stdout=subprocess.PIPE, text=True)
        for line in self._proc.stdout:  # type: ignore[union-attr]
            if self._stop.is_set():
                break
            rails = parse_tegrastats_line(line)
            total = total_from_rails(rails)
            if total is not None:
                self._samples.append(total)
            for k, v in rails.items():
                self._rails.setdefault(k, []).append(v)

    def _poll_smi(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=3,
                ).stdout.strip().splitlines()
                if out:
                    self._samples.append(float(out[0]))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            time.sleep(self.interval)

    def summary(self, n_inferences: int = 0) -> Dict[str, object]:
        dur = max(self._t1 - self._t0, 1e-9)
        if not self._samples:
            return {"backend": self.backend, "available": False}
        s = np.asarray(self._samples)
        out: Dict[str, object] = {
            "backend": self.backend,
            "available": True,
            "samples": int(s.size),
            "mean_w": float(s.mean()),
            "peak_w": float(s.max()),
            "duration_s": dur,
            "energy_j": float(s.mean() * dur),
        }
        if n_inferences:
            out["mj_per_inference"] = float(s.mean() * dur / n_inferences * 1000.0)
        if self.backend == "tegrastats":
            out["rails_mean_w"] = {k: float(np.mean(v)) for k, v in self._rails.items()}
            if "VDD_IN" not in self._rails:
                out["note"] = "No VDD_IN rail, total is a sum of rails and may double count. Check your module's rail list."
        if self.backend == "nvidia-smi":
            out["note"] = "GPU board power only, excludes CPU and the rest of the system."
        return out
