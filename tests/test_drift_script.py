import json
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _video(path, level, n=60, seed=0):
    rng = np.random.default_rng(seed)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 64))
    for _ in range(n):
        w.write(np.clip(rng.normal(level, 25, (64, 96, 3)), 0, 255).astype(np.uint8))
    w.release()


def test_drift_report_flags_dark_video_and_not_same_video(tmp_path):
    day, day2, night = str(tmp_path / "d.mp4"), str(tmp_path / "d2.mp4"), str(tmp_path / "n.mp4")
    _video(day, 140, seed=1); _video(day2, 140, seed=2); _video(night, 30, seed=3)
    env = dict(os.environ)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "drift_report.py"), day, night, "1", "synthetic"], capture_output=True, text=True, cwd=tmp_path, env=env)
    assert r.returncode == 0, r.stderr
    d = json.load(open(tmp_path / "results" / "offline" / "drift_report.json"))
    assert d["metrics"]["brightness"]["drift"] is True and d["data_source"] == "synthetic"
    r2 = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "drift_report.py"), day, day2, "1", "synthetic"], capture_output=True, text=True, cwd=tmp_path, env=env)
    assert r2.returncode == 0
    assert json.load(open(tmp_path / "results" / "offline" / "drift_report.json"))["metrics"]["brightness"]["drift"] is False
