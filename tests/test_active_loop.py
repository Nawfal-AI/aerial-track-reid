import json

import numpy as np
import pytest

from aerialtrack.active import (
    STRATEGIES, binary_entropy, image_uncertainty, kcenter_greedy, run_toy_learning_curve, score_images, select_batch,
    toy_experiment,
)
from aerialtrack.cycle import Decision, PromotionGate, RetrainTrigger, simulate_night_drift
from aerialtrack.labelio import (
    annotation_effort, labelstudio_export_to_yolo, ls_label_config, write_tasks, write_yolo_labels, yolo_to_ls_tasks,
)
from aerialtrack.monitor import DriftMonitor, StreamingMonitor, centroid_distances, frame_stats, ks_test, psi

# ----------------------------------------------------------------------------- active learning


def test_entropy_peaks_at_half():
    assert binary_entropy(np.array([0.5]))[0] == pytest.approx(1.0)
    assert binary_entropy(np.array([0.99]))[0] < 0.1
    assert binary_entropy(np.array([0.3]))[0] == pytest.approx(binary_entropy(np.array([0.7]))[0])


def test_image_uncertainty_methods_and_empty():
    borderline, confident = [0.5, 0.45], [0.95, 0.99]
    for m in ("mean", "max", "sum"):
        assert image_uncertainty(borderline, m) > image_uncertainty(confident, m)
    assert image_uncertainty([], empty_score=0.3) == 0.3
    assert image_uncertainty([0.5, 0.5], "sum") == pytest.approx(2 * image_uncertainty([0.5, 0.5], "mean"))
    with pytest.raises(ValueError):
        image_uncertainty([0.5], "nope")
    assert score_images([[0.5], [0.99], []]).shape == (3,)


def test_kcenter_covers_clusters():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], float)
    X = np.concatenate([c + rng.normal(0, 0.3, (50, 2)) for c in centers])
    idx = kcenter_greedy(X, 4, rng=np.random.default_rng(1))
    assert len(set(idx.tolist())) == 4
    assert len({int(i) // 50 for i in idx}) == 4      # one pick per cluster


def test_kcenter_avoids_already_labeled_region():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 0.2, (30, 2)), rng.normal(8, 0.2, (30, 2))])
    idx = kcenter_greedy(X, 3, labeled_features=X[:5])
    assert (idx >= 30).sum() >= 1 and idx[0] >= 30


def test_select_batch_strategies_return_unique_valid_indices():
    rng = np.random.default_rng(0)
    n, k = 200, 10
    unc, feats = rng.random(n), rng.normal(size=(n, 4))
    for s in STRATEGIES:
        idx = select_batch(s, k, n, np.random.default_rng(1), uncertainty=unc, features=feats, labeled_features=feats[:5])
        assert len(idx) == k and len(set(idx.tolist())) == k and idx.min() >= 0 and idx.max() < n
    top = select_batch("uncertainty", k, n, rng, uncertainty=unc)
    assert set(top.tolist()) == set(np.argsort(-unc)[:k].tolist())
    hyb = select_batch("hybrid", k, n, np.random.default_rng(1), uncertainty=unc, features=feats)
    assert set(hyb.tolist()) <= set(np.argsort(-unc)[: k * 5].tolist())    # hybrid stays inside the shortlist
    with pytest.raises(ValueError):
        select_batch("uncertainty", k, n, rng)
    with pytest.raises(ValueError):
        select_batch("magic", k, n, rng)
    assert len(select_batch("random", 500, 20, rng)) == 20                 # k larger than the pool


def test_toy_curve_protocol():
    r = run_toy_learning_curve("random", 0, rounds=4)
    assert r["n_labeled"] == [10, 20, 30, 40, 50]
    assert r["accuracy"][-1] > r["accuracy"][0] - 0.02
    assert run_toy_learning_curve("hybrid", 3, rounds=3) == run_toy_learning_curve("hybrid", 3, rounds=3)


def test_toy_experiment_reports_paired_statistics():
    out = toy_experiment(seeds=range(4), rounds=3)
    assert set(out) == set(STRATEGIES) and "paired_vs_random" not in out["random"]
    for s in STRATEGIES[1:]:
        assert set(out[s]["paired_vs_random"]) == {"mean_diff", "std_error"}
    assert all(out[s]["area_under_curve"] > 0.7 for s in out)


# ----------------------------------------------------------------------------- Label Studio
CLASSES = ["person", "car"]


def test_label_config_lists_classes():
    xml = ls_label_config(CLASSES)
    assert '<Label value="person"/>' in xml and "RectangleLabels" in xml


def test_tasks_roundtrip_through_a_simulated_annotator(tmp_path):
    items = [{"image": "f/a.jpg", "width": 200, "height": 100, "boxes": [(0, 0.5, 0.5, 0.2, 0.4, 0.55), (1, 0.25, 0.25, 0.1, 0.1, 0.9)]}]
    tasks = yolo_to_ls_tasks(items, CLASSES)
    v = tasks[0]["predictions"][0]["result"][0]["value"]
    assert v["x"] == pytest.approx(40.0) and v["y"] == pytest.approx(30.0) and v["width"] == pytest.approx(20.0)
    write_tasks(tasks, str(tmp_path / "t.json"))
    assert json.load(open(tmp_path / "t.json"))[0]["data"]["image"].endswith("f/a.jpg")
    # annotator keeps the first box, deletes the second, adds a new car
    keep = tasks[0]["predictions"][0]["result"][0]
    new = {"type": "rectanglelabels", "value": {"x": 60.0, "y": 60.0, "width": 10.0, "height": 20.0, "rectanglelabels": ["car"]}}
    export = [dict(tasks[0], annotations=[{"was_cancelled": False, "updated_at": "2026-01-02", "result": [keep, new]}])]
    lab = labelstudio_export_to_yolo(export, CLASSES)
    assert list(lab) == ["a"]
    first = lab["a"][0].split()
    assert first[0] == "0" and float(first[1]) == pytest.approx(0.5) and float(first[3]) == pytest.approx(0.2)
    assert lab["a"][1].split()[0] == "1"
    assert write_yolo_labels(lab, str(tmp_path / "labels")) == 1
    eff = annotation_effort(export)
    assert eff == {"kept": 1, "added": 1, "removed": 1, "precision_of_preannotations": 0.5}


def test_export_skips_tasks_without_usable_annotation_and_uses_newest():
    t_skip = {"data": {"image": "/data/local-files/?d=x/skip.jpg"}, "annotations": [{"was_cancelled": True, "result": []}]}
    old = {"updated_at": "2026-01-01", "result": [{"type": "rectanglelabels", "value": {"x": 0, "y": 0, "width": 10, "height": 10, "rectanglelabels": ["person"]}}]}
    new = {"updated_at": "2026-02-01", "result": []}
    t_new = {"data": {"image": "/data/upload/3/ab12-img7.jpg"}, "annotations": [old, new]}
    lab = labelstudio_export_to_yolo([t_skip, t_new], CLASSES, strip_prefix_sep="-")
    assert "skip" not in lab and lab == {"img7": []}   # newest annotation says: empty image


# ----------------------------------------------------------------------------- drift monitoring
def test_psi_zero_for_same_distribution_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    assert psi(a, rng.normal(0, 1, 2000)) < 0.05
    assert psi(a, rng.normal(1.5, 1, 2000)) > 0.25
    assert psi(a, a) == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        psi([], [1.0])


def test_ks_and_centroid_distance():
    rng = np.random.default_rng(0)
    s, p = ks_test(rng.normal(0, 1, 500), rng.normal(2, 1, 500))
    assert s > 0.5 and p < 1e-6
    emb = rng.normal(size=(100, 8)) + 5.0
    c = emb.mean(0)
    d_in = centroid_distances(emb, c)
    d_out = centroid_distances(rng.normal(size=(100, 8)) - 5.0, c)
    assert d_in.mean() < 0.2 < d_out.mean()


def test_monitor_flags_shift_and_ignores_noise():
    rng = np.random.default_rng(0)
    ref = {"brightness": rng.normal(120, 10, 500), "mean_confidence": rng.normal(0.7, 0.05, 500)}
    m = DriftMonitor(ref)
    same = m.report({"brightness": rng.normal(120, 10, 300), "mean_confidence": rng.normal(0.7, 0.05, 300)})
    assert m.drifted(same) == []
    dark = m.report({"brightness": rng.normal(60, 10, 300), "mean_confidence": rng.normal(0.7, 0.05, 300)})
    assert m.drifted(dark) == ["brightness"] and dark["brightness"]["level"] == "major"


def test_relative_change_guard_blocks_tiny_shift_on_constant_reference():
    ref = {"x": np.full(200, 100.0) + np.random.default_rng(0).normal(0, 0.01, 200)}
    rep = DriftMonitor(ref).report({"x": np.full(200, 100.5) + np.random.default_rng(1).normal(0, 0.01, 200)})
    assert rep["x"]["psi"] > 0.25 and rep["x"]["drift"] is False     # statistically different, practically irrelevant


def test_frame_stats_and_streaming_alert():
    img = np.full((32, 32, 3), 100, np.uint8)
    st = frame_stats(img, [0.9, 0.5])
    assert st["brightness"] == pytest.approx(100.0) and st["n_detections"] == 2 and st["mean_confidence"] == pytest.approx(0.7)
    rng = np.random.default_rng(0)
    sm = StreamingMonitor(DriftMonitor({"brightness": rng.normal(120, 5, 300)}), window=100, check_every=20)
    alerts = [sm.add({"brightness": float(rng.normal(120, 5))}) for _ in range(150)]
    assert not any(alerts)
    alerts = [sm.add({"brightness": float(rng.normal(50, 5))}) for _ in range(150)]
    assert any(alerts) and sm.alerts[0]["signals"] == ["brightness"]


# ----------------------------------------------------------------------------- trigger and gate
def test_trigger_decisions_and_cooldown():
    t = RetrainTrigger(min_new_labels=100, cooldown_frames=1000)
    assert t.decide(10, [], 500).action == "none"
    d = t.decide(10, ["brightness"], 20)
    assert d.action == "collect" and "20 of 100" in d.reasons[1]
    assert t.decide(10, ["brightness"], 150).action == "retrain"
    t.mark_retrained(10)
    assert t.decide(500, ["brightness"], 150).action == "none"
    assert t.decide(1200, ["brightness"], 150).action == "retrain"
    assert isinstance(d, Decision)


PROD = {"map50": 0.60, "per_class": {"person": 0.50, "car": 0.80}, "latency_ms": 20.0, "n_val": 500}


def test_gate_accepts_a_clear_improvement():
    cand = {"map50": 0.64, "per_class": {"person": 0.58, "car": 0.79}, "latency_ms": 21.0, "n_val": 500}
    ok, why = PromotionGate().check(cand, PROD)
    assert ok and why == []


def test_gate_rejects_each_failure_mode():
    g = PromotionGate()
    base = {"map50": 0.64, "per_class": {"person": 0.58, "car": 0.79}, "latency_ms": 21.0, "n_val": 500}
    cases = {
        "gain": dict(base, map50=0.601),
        "regress": dict(base, per_class={"person": 0.70, "car": 0.70}),
        "latency": dict(base, latency_ms=30.0),
        "small": dict(base, n_val=20),
        "missing": dict(base, per_class={"person": 0.6}),
    }
    for name, cand in cases.items():
        ok, why = g.check(cand, PROD)
        assert not ok and why, name


def test_night_drift_simulation_detects_without_false_alarms():
    r = simulate_night_drift(seed=0)
    assert r["first_alert"] is not None and 0 <= r["delay_frames"] <= 100
    assert r["false_alarms_before_drift"] == 0 and r["decision"] == "retrain"


def test_pool_experiment_bookkeeping_with_stub_model():
    from aerialtrack.active import run_pool_experiment

    rng = np.random.default_rng(0)
    n = 300
    feats = rng.normal(size=(n, 5))
    trained_on, scored = [], []

    def train_and_eval(idx):
        assert len(set(idx)) == len(idx)           # never the same image twice
        trained_on.append(list(idx))
        return 0.1 + 0.001 * len(idx)

    def score_pool(idx):
        scored.append(list(idx))
        assert not set(idx) & set(trained_on[-1])  # only unlabeled images are scored
        return rng.random(len(idx))

    for strat in ("random", "uncertainty", "hybrid"):
        trained_on.clear(); scored.clear()
        r = run_pool_experiment(strat, n, feats, train_and_eval, score_pool, init=20, batch=10, rounds=3, seed=1)
        assert r["n_labeled"] == [20, 30, 40, 50] and len(r["map50"]) == 4
        assert len(scored) == (0 if strat == "random" else 3)
    first = {s: run_pool_experiment(s, n, feats, lambda i: 0.0, lambda i: rng.random(len(i)), init=20, batch=10, rounds=1, seed=7) for s in ("random", "hybrid")}
    assert first["random"]["n_labeled"] == first["hybrid"]["n_labeled"]
