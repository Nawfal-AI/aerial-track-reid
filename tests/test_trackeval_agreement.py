"""Cross-check the built in metrics against TrackEval when it is installed."""
import os
import subprocess
import sys

import pytest

from aerialtrack.config import Config, ReIDConfig, TrackerConfig
from aerialtrack.metrics import evaluate_mot
from aerialtrack.pipeline import run_pipeline, to_eval_rows, write_mot_txt
from aerialtrack.reid import HistogramEmbedder
from aerialtrack.sim import Scenario, SimConfig, SimDetector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_matches_trackeval(tmp_path):
    pytest.importorskip("trackeval")
    s = Scenario(SimConfig(frames=200, seed=1))
    cfg = Config(tracker=TrackerConfig(track_buffer=20, with_reid=True), reid=ReIDConfig(enabled=True))
    rows, _ = run_pipeline(s.frames(), SimDetector(s), HistogramEmbedder(), cfg)
    ann, pred = tmp_path / "ann", tmp_path / "pred"
    ann.mkdir()
    pred.mkdir()
    with open(ann / "seqA.txt", "w") as f:
        for fr, i, x1, y1, x2, y2 in s.gt_rows():
            f.write(f"{fr},{i},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,1,0,0\n")
    write_mot_txt(rows, str(pred / "seqA.txt"))
    out = tmp_path / "te"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "prepare_trackeval.py"), str(ann), str(pred), str(out), "person"], check=True, capture_output=True)
    res = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_trackeval.py"), str(out)], check=True, capture_output=True, text=True)
    te = {l.split()[0]: float(l.split()[1]) for l in res.stdout.splitlines() if l.split() and l.split()[0] in ("MOTA", "IDF1", "IDSW")}
    mine = evaluate_mot(s.gt_rows(), to_eval_rows(rows))
    # rows are written with 2 decimals, so allow a tiny tolerance
    assert abs(te["IDF1"] - 100 * mine["IDF1"]) < 1.0
    assert abs(te["MOTA"] - 100 * mine["MOTA"]) < 1.0
    assert abs(te["IDSW"] - mine["IDSW"]) <= 1


def test_run_trackeval_writes_envelope_json(tmp_path):
    pytest.importorskip("trackeval")
    import json

    s = Scenario(SimConfig(frames=120, seed=2))
    rows, _ = run_pipeline(s.frames(), SimDetector(s), HistogramEmbedder(), Config(tracker=TrackerConfig(track_buffer=20)))
    ann, pred = tmp_path / "ann", tmp_path / "pred"
    ann.mkdir()
    pred.mkdir()
    with open(ann / "seqA.txt", "w") as f:
        for fr, i, x1, y1, x2, y2 in s.gt_rows():
            f.write(f"{fr},{i},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,1,0,0\n")
    write_mot_txt(rows, str(pred / "seqA.txt"))
    out = tmp_path / "te"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "prepare_trackeval.py"), str(ann), str(pred), str(out), "person"], check=True, capture_output=True)
    js = tmp_path / "res" / "tk.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_trackeval.py"), str(out), str(js)], check=True, capture_output=True, text=True)
    d = json.loads(js.read_text())
    assert d["kind"] == "trackeval" and d["data_source"] == "synthetic" and {"HOTA", "IDF1", "MOTA", "IDSW"} <= set(d["metrics"])
