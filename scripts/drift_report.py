"""Compare two videos with the label free drift monitor: a reference (for example daylight) and a new one.

Usage:
    python scripts/drift_report.py REFERENCE_VIDEO CURRENT_VIDEO [STEP] [real|synthetic]

Every STEP th frame (default 5) is reduced to brightness, contrast and sharpness. Each signal is compared
with the population stability index and the Kolmogorov Smirnov test (aerialtrack.monitor). Prints the
verdict per signal and writes results/real/drift_report.json when the label is real.
Runs on a CPU. Detector confidence and detection counts can be added with the Python API
(frame_stats(frame, scores)) when a detector is available.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aerialtrack.monitor import DriftMonitor, frame_stats  # noqa: E402
from aerialtrack.summary import envelope, save_result  # noqa: E402


def collect(path: str, step: int):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    out = {"brightness": [], "contrast": [], "sharpness": []}
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            f = cv2.resize(f, (320, int(f.shape[0] * 320 / f.shape[1])), interpolation=cv2.INTER_AREA)
            for k, v in frame_stats(f).items():
                out[k].append(v)
        i += 1
    return {k: np.array(v) for k, v in out.items()}


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    source = sys.argv[4] if len(sys.argv) > 4 else "real"
    ref, cur = collect(sys.argv[1], step), collect(sys.argv[2], step)
    rep = DriftMonitor(ref).report(cur)
    for k, v in rep.items():
        print(f"{k:12s} psi {v['psi']:.3f}  ks {v['ks_stat']:.3f}  relative change {v['rel_change']:.2f}  level {v['level']}  drift {v['drift']}")
    metrics = {k: {m: v[m] for m in ("psi", "ks_stat", "rel_change", "level", "drift")} for k, v in rep.items()}
    metrics["frames_reference"], metrics["frames_current"] = int(len(ref["brightness"])), int(len(cur["brightness"]))
    print(save_result(envelope("drift_report_videos", metrics, data_source=source, notes=f"Every {step}th frame, reduced to 320 pixels wide."),
                      "results/real" if source == "real" else "results/offline", "drift_report"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
