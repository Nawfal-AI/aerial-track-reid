import json
import os

import cv2
import numpy as np
import pytest

from aerialtrack.cli import main
from aerialtrack.summary import EXPERIMENTS, envelope, exp_active_learning, exp_geolocation, exp_privacy, exp_segmentation, exp_vlm_mock, save_result, summarize


def test_envelope_has_required_fields():
    e = envelope("k", {"a": 1})
    assert {"kind", "data_source", "device_class", "hardware", "created", "notes", "metrics"} <= set(e)
    assert e["data_source"] == "synthetic" and e["device_class"] == "cpu"


def test_every_experiment_is_registered():
    assert set(EXPERIMENTS) == {"tracking", "lowlight", "active_learning", "drift", "vlm_mock", "geolocation", "privacy", "segmentation"}


def test_geolocation_is_exact_without_noise_and_worse_when_oblique():
    m = exp_geolocation(n=60)["metrics"]
    for p in (90, 60, 45):
        assert m[f"pitch_{p}|no_noise"]["median_m"] < 1e-6
    assert m["pitch_45|typical_noise"]["p90_m"] > m["pitch_90|typical_noise"]["p90_m"]


def test_privacy_experiment_blurs_every_person_outside():
    m = exp_privacy()["metrics"]
    a, b = m["persons_outside_blurred"].split(" of ")
    assert a == b and m["geocage_checks_passed"] == m["geocage_checks_total"] == 4


def test_segmentation_experiment_beats_box_baseline():
    m = exp_segmentation(n=8)["metrics"]
    assert m["grabcut"]["mean_iou"] > m["box_baseline"]["mean_iou"] + 0.1


def test_vlm_mock_and_active_learning_experiments_have_expected_keys():
    assert "cascade_cost_example" in exp_vlm_mock()["metrics"]
    assert set(exp_active_learning()["metrics"]) == {"random", "uncertainty", "diversity", "hybrid"}


def test_summarize_separates_real_from_synthetic_and_has_no_long_dashes(tmp_path):
    real, off = tmp_path / "real", tmp_path / "offline"
    save_result(envelope("detector_eval", {"map50": 0.41}, data_source="real", device_class="desktop_gpu", hardware="T4", notes="a \u2014 b -- c"), str(real), "det")
    save_result(envelope("toy", {"x": {"y": 1.5}}), str(off), "toy")
    (off / "broken.json").write_text("{not json")
    (off / "other.json").write_text(json.dumps({"hello": 1}))
    out = tmp_path / "RESULTS.md"
    text = summarize([str(real), str(off)], str(out))
    assert out.read_text() == text
    i_real, i_syn = text.index("## Results on real data"), text.index("## Synthetic results")
    assert i_real < text.index("detector_eval") < i_syn < text.index("toy")
    assert "map50: 0.410" in text and "x / y: 1.500" in text and "device class desktop_gpu" in text
    for bad in ("\u2014", "\u2013", "--", "---"):
        assert bad not in text


def test_summarize_with_no_files_says_so(tmp_path):
    text = summarize([str(tmp_path / "none")], str(tmp_path / "R.md"))
    assert "None yet. Run the steps in docs/LAB_RUNBOOK.md" in text and "None yet. Run `python -m aerialtrack labdemo`" in text


def test_cli_labdemo_subset_and_summarize(tmp_path, capsys):
    out = str(tmp_path / "off")
    assert main(["labdemo", "-o", out, "--only", "vlm_mock", "privacy"]) == 0
    assert sorted(os.listdir(out)) == ["privacy.json", "vlm_mock.json"]
    md = str(tmp_path / "R.md")
    assert main(["summarize", out, "-o", md]) == 0
    assert "vlm_benchmark_mock" in open(md).read()


def test_cli_privacy_blurs_outside_polygon(tmp_path):
    src, dst = str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4")
    w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    rng = np.random.default_rng(0)
    for _ in range(5):
        w.write(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    w.release()
    assert main(["privacy", src, dst, "16,16;48,16;48,48;16,48", "-b", "8"]) == 0
    cap = cv2.VideoCapture(dst)
    ok, f = cap.read()
    assert ok and f[:8, :8].astype(float).std() < f[24:40, 24:40].astype(float).std() / 2   # corner flattened, centre keeps noise
    assert main(["privacy", str(tmp_path / "missing.mp4"), dst, "0,0;1,0;1,1"]) == 1


def test_run_pipeline_preprocess_hook_is_applied():
    from aerialtrack.config import Config
    from aerialtrack.pipeline import run_pipeline
    from aerialtrack.sim import Scenario, SimConfig, SimDetector

    sc = Scenario(SimConfig(seed=0, frames=5))
    seen = []
    run_pipeline(sc.frames(), SimDetector(sc), None, Config(), preprocess=lambda f: (seen.append(1), f)[1])
    assert len(seen) == 5
