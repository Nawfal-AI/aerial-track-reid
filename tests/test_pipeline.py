import os

import numpy as np

from aerialtrack.config import Config, ReIDConfig, TrackerConfig
from aerialtrack.metrics import evaluate_mot
from aerialtrack.pipeline import run_pipeline, to_eval_rows, write_mot_txt
from aerialtrack.reid import HistogramEmbedder
from aerialtrack.sim import Scenario, SimConfig, SimDetector


def _run(cfg, scenario):
    rows, linker = run_pipeline(scenario.frames(), SimDetector(scenario), HistogramEmbedder(), cfg)
    return evaluate_mot(scenario.gt_rows(), to_eval_rows(rows)), rows, linker


def test_gallery_relink_improves_identity_metrics_on_occlusion_scenario():
    s = Scenario(SimConfig(seed=0))
    base, _, _ = _run(Config(tracker=TrackerConfig(track_buffer=20)), s)
    full, _, linker = _run(
        Config(tracker=TrackerConfig(track_buffer=20, with_reid=True), reid=ReIDConfig(enabled=True)), s
    )
    assert full["IDF1"] > base["IDF1"] + 0.1
    assert full["IDSW"] < base["IDSW"]
    assert full["pred_ids"] < base["pred_ids"]
    assert len(linker.relinks) >= 1


def test_improvement_holds_across_seeds():
    wins = 0
    for seed in range(1, 5):
        s = Scenario(SimConfig(seed=seed))
        base, _, _ = _run(Config(tracker=TrackerConfig(track_buffer=20)), s)
        full, _, _ = _run(
            Config(tracker=TrackerConfig(track_buffer=20, with_reid=True), reid=ReIDConfig(enabled=True)), s
        )
        wins += full["IDF1"] >= base["IDF1"]
    assert wins >= 3


def test_class_filter_and_mot_file(tmp_path):
    s = Scenario(SimConfig(frames=60, seed=2))
    cfg = Config(tracker=TrackerConfig(), classes=[5])  # nothing has class 5
    rows, _ = run_pipeline(s.frames(), SimDetector(s), None, cfg)
    assert rows == []
    rows, _ = run_pipeline(s.frames(), SimDetector(s), None, Config())
    p = os.path.join(tmp_path, "pred.txt")
    write_mot_txt(rows, p)
    first = open(p).readline().strip().split(",")
    assert len(first) == 10 and int(first[0]) >= 1
