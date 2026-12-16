"""Result files and the plain summary.

Every experiment in this repository writes one JSON file with the same envelope:

  {"kind": "...", "data_source": "synthetic" or "real", "device_class": "cpu" ..., "hardware": "...",
   "created": "...", "notes": "...", "metrics": {...}}

labdemo runs every experiment that needs no GPU, dataset or account and writes results/offline/*.json,
all marked synthetic. Runs on real data (scripts and notebooks) write the same envelope into results/real/.
summarize reads both folders and writes RESULTS.md as a plain bullet list, keeping synthetic and real
results in separate sections so one can never be mistaken for the other.
"""
from __future__ import annotations

import glob
import json
import os
import platform
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

import numpy as np


def envelope(kind: str, metrics: Dict, data_source: str = "synthetic", device_class: str = "cpu", hardware: Optional[str] = None, notes: str = "") -> Dict:
    return {"kind": kind, "data_source": data_source, "device_class": device_class, "hardware": hardware or platform.platform(),
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "notes": notes, "metrics": metrics}


def save_result(res: Dict, folder: str, name: str) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return path


# ----------------------------------------------------------------------------- experiments (all CPU, synthetic)
def exp_tracking(seeds=range(5)) -> Dict:
    from .config import Config, ReIDConfig, TrackerConfig
    from .metrics import evaluate_mot
    from .pipeline import run_pipeline, to_eval_rows
    from .reid import HistogramEmbedder
    from .sim import Scenario, SimConfig, SimDetector

    variants = {
        "bytetrack_baseline": Config(tracker=TrackerConfig(track_buffer=20)),
        "gallery_relink": Config(tracker=TrackerConfig(track_buffer=20, with_reid=True), reid=ReIDConfig(enabled=True)),
    }
    out: Dict[str, Dict[str, float]] = {}
    for name, cfg in variants.items():
        idf1, idsw = [], []
        for s in seeds:
            sc = Scenario(SimConfig(seed=s))
            rows, _ = run_pipeline(sc.frames(), SimDetector(sc), HistogramEmbedder(), cfg)
            m = evaluate_mot(sc.gt_rows(), to_eval_rows(rows))
            idf1.append(m["IDF1"])
            idsw.append(m["IDSW"])
        out[name] = {"mean_idf1": float(np.mean(idf1)), "mean_id_switches": float(np.mean(idsw)), "seeds": len(list(seeds))}
    return envelope("tracking_identity_recovery", out, notes="Synthetic occlusion scenario with the built in metrics. Not real aerial footage.")


def exp_lowlight(seeds=(0, 1, 2)) -> Dict:
    from .lowlight import appearance_robustness
    from .reid import HistogramEmbedder
    from .sim import Scenario, SimConfig

    acc: Dict[str, List[float]] = {}
    for s in seeds:
        for r in appearance_robustness(Scenario(SimConfig(seed=s)), HistogramEmbedder(), seed=s):
            acc.setdefault(f"gain_{r['gain']}|{r['enhancement']}", []).append(r["rank1"])
    return envelope("lowlight_appearance_cue", {k: float(np.mean(v)) for k, v in acc.items()},
                    notes="Rank 1 identity matching with a colour histogram after simulated darkening, mean over seeds. Tests the cue, not a detector. Thermal frames have no colour, so this cue does not apply there.")


def exp_active_learning() -> Dict:
    from .active import toy_experiment

    r = toy_experiment(seeds=range(20))
    return envelope("active_learning_toy", {s: {"area_under_curve": v["area_under_curve"], **(v.get("paired_vs_random") or {})} for s, v in r.items()},
                    notes="Logistic regression on synthetic points, 20 seeds, 12 rounds of 10 labels. Shows the protocol, not the savings on a real detector.")


def exp_drift(seeds=range(8)) -> Dict:
    from .cycle import simulate_night_drift

    rs = [simulate_night_drift(seed=s) for s in seeds]
    return envelope("drift_monitoring_night", {
        "runs": len(rs), "alerts_raised": sum(r["first_alert"] is not None for r in rs),
        "mean_delay_frames": float(np.mean([r["delay_frames"] for r in rs if r["delay_frames"] is not None])),
        "false_alarms_total": int(sum(r["false_alarms_before_drift"] for r in rs)), "decision": rs[0]["decision"]},
        notes="Light drops to 15 percent at frame 400 of a synthetic stream. Monitors brightness, contrast and sharpness with PSI and KS.")


def exp_vlm_mock() -> Dict:
    from .vlm import MockVLM, benchmark, cascade_cost_report, make_synthetic_cases

    cases = make_synthetic_cases(100, seed=0)
    rows = {st: benchmark(MockVLM(style=st, seed=1), cases, "json") for st in ("json", "fenced_trailing_comma", "truncated", "prose")}
    keep = ("accuracy", "f1", "false_alarm_rate", "format_failure_rate", "repaired_rate")
    return envelope("vlm_benchmark_mock", {
        "parser_by_reply_style": {k: {m: v[m] for m in keep} for k, v in rows.items()},
        "cascade_cost_example": cascade_cost_report(n_frames=54000, fps=30, cascade_calls=12, seconds_per_call=2.0)},
        notes="MockVLM, not a real model. The numbers check the parser and the benchmark code. cascade_cost_example assumes 12 events in 30 minutes and 2 s per call.")


def exp_geolocation(n: int = 400, seed: int = 0) -> Dict:
    from .geometry3d import Camera, locate_detection_on_ground, pose_from_yaw_pitch, project

    rng = np.random.default_rng(seed)
    cam = Camera.from_fov(1280, 720, 90.0)
    out: Dict[str, Dict[str, float]] = {}
    for pitch in (90.0, 60.0, 45.0):
        for label, (sy, sp, sh, sp_pos) in {"no_noise": (0, 0, 0, 0), "typical_noise": (1.0, 1.0, 1.0, 1.0)}.items():
            errs = []
            R = pose_from_yaw_pitch(30.0, pitch)
            t = np.array([0.0, 0.0, 40.0])
            for _ in range(n):
                # random ground point whose foot lands inside the image
                for _try in range(200):
                    g = np.array([rng.uniform(-60, 60), rng.uniform(-10, 120), 0.0])
                    uv, depth = project(cam, R, t, g[None])
                    if depth[0] > 0 and 20 < uv[0, 0] < 1260 and 20 < uv[0, 1] < 700:
                        break
                else:
                    continue
                Rn = pose_from_yaw_pitch(30.0 + rng.normal(0, sy), pitch + rng.normal(0, sp))
                tn = t + np.array([rng.normal(0, sp_pos), rng.normal(0, sp_pos), rng.normal(0, sh)])
                box = np.array([uv[0, 0] - 10, uv[0, 1] - 40, uv[0, 0] + 10, uv[0, 1]])
                est = locate_detection_on_ground(cam, Rn, tn, box)
                errs.append(float(np.linalg.norm(est[:2] - g[:2])))
            e = np.array(errs)
            out[f"pitch_{int(pitch)}|{label}"] = {"median_m": float(np.median(e)), "p90_m": float(np.percentile(e, 90)), "n": int(len(e))}
    return envelope("geolocation_error", out, notes="Flat ground, 40 m altitude, 90 degree horizontal field of view. typical_noise is 1 degree yaw and pitch, 1 m position and altitude. Pose noise only, no detector error.")


def exp_privacy() -> Dict:
    from .geometry3d import Camera, pose_from_yaw_pitch
    from .privacy import Geocage, PrivacyFilter, point_in_polygon
    from .sim import Scenario, SimConfig

    sc = Scenario(SimConfig(seed=0, frames=60))
    poly = np.array([[40, 40], [300, 40], [300, 440], [40, 440]], float)     # property outline in the image
    pf = PrivacyFilter(poly, mode="persons_outside", block=8)
    inside_unchanged = outside_changed = n_in = n_out = 0
    rng = np.random.default_rng(0)
    for t in range(0, 60, 3):
        # texture on top of the flat synthetic people, so that pixelation visibly changes a patch
        img = np.clip(sc.render(t).astype(np.float64) + rng.normal(0, 12, (480, 640, 3)), 0, 255).astype(np.uint8)
        boxes = sc.track[t]
        out = pf.apply(img, boxes, np.zeros(len(boxes)))
        for b in boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            patch_in, patch_out = img[y1:y2, x1:x2], out[y1:y2, x1:x2]
            if point_in_polygon(((b[0] + b[2]) / 2, b[3]), poly):
                n_in += 1
                inside_unchanged += int(np.array_equal(patch_in, patch_out))
            else:
                n_out += 1
                outside_changed += int(not np.array_equal(patch_in, patch_out))
    cage = Geocage(np.array([[0, 0], [60, 0], [60, 40], [0, 40]], float), max_altitude_m=40, min_altitude_m=5, margin_m=3)
    checks = {"inside_ok": cage.waypoint_allowed([30, 20, 20]), "near_edge_rejected": not cage.waypoint_allowed([1, 20, 20]),
              "too_high_rejected": not cage.waypoint_allowed([30, 20, 50]), "path_leaving_rejected": not cage.path_allowed([30, 20, 20], [90, 20, 20])}
    return envelope("privacy_filter_and_geocage", {
        "persons_inside_left_untouched_by_blur": f"{inside_unchanged} of {n_in}", "persons_outside_blurred": f"{outside_changed} of {n_out}",
        "geocage_checks_passed": int(sum(checks.values())), "geocage_checks_total": len(checks)},
        notes="Synthetic scene, persons_outside mode. A person inside the property can be partly blurred when the box overlaps a blurred person outside, which errs on the safe side. Checks the logic, not that a real detector finds every person.")


def exp_segmentation(n: int = 30, seed: int = 0) -> Dict:
    import cv2

    from .segmentation import box_to_mask, compare_masks, grabcut_mask

    rng = np.random.default_rng(seed)
    pseudo, boxes_m, gts = [], [], []
    for _ in range(n):
        H, W = 240, 320
        img = rng.integers(80, 140, (H, W, 3)).astype(np.float64)
        gt = np.zeros((H, W), np.uint8)
        cx, cy, a, b = rng.integers(100, 220), rng.integers(80, 160), rng.integers(15, 40), rng.integers(30, 70)
        cv2.ellipse(gt, (int(cx), int(cy)), (int(a), int(b)), float(rng.integers(0, 90)), 0, 360, 1, -1)
        col = rng.integers(0, 255, 3)
        while np.abs(col - 110).max() < 35:
            col = rng.integers(0, 255, 3)
        img[gt > 0] = col
        img = np.clip(img + rng.normal(0, 14, img.shape), 0, 255).astype(np.uint8)
        ys, xs = np.nonzero(gt)
        box = (xs.min() - 2, ys.min() - 2, xs.max() + 3, ys.max() + 3)
        pseudo.append(grabcut_mask(img, box))
        boxes_m.append(box_to_mask((H, W), box))
        gts.append(gt > 0)
    return envelope("pseudo_mask_quality", {"grabcut": compare_masks(pseudo, gts), "box_baseline": compare_masks(boxes_m, gts)},
                    notes="Noisy coloured ellipses on a noisy background. An easy case: real aerial people are small and cluttered, so expect lower numbers.")


EXPERIMENTS: Dict[str, Callable[[], Dict]] = {
    "tracking": exp_tracking, "lowlight": exp_lowlight, "active_learning": exp_active_learning, "drift": exp_drift,
    "vlm_mock": exp_vlm_mock, "geolocation": exp_geolocation, "privacy": exp_privacy, "segmentation": exp_segmentation,
}


def run_labdemo(out_dir: str, only: Optional[List[str]] = None, echo: Callable[[str], None] = print) -> Dict[str, str]:
    paths = {}
    for name, fn in EXPERIMENTS.items():
        if only and name not in only:
            continue
        paths[name] = save_result(fn(), out_dir, name)
        echo(f"wrote {paths[name]}")
    return paths


# ----------------------------------------------------------------------------- summary
def _num(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"
    return str(v)


def _flat(d: Dict, prefix: str = "") -> List[str]:
    lines = []
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            lines += _flat(v, key + " / ")
        else:
            lines.append(f"{key}: {_num(v)}")
    return lines


def _render_one(res: Dict) -> List[str]:
    head = f"{res['kind']} ({res['data_source']}, device class {res['device_class']}, {res['created']})"
    out = [f"- {head}"]
    if res.get("notes"):
        out.append(f"  - Note: {res['notes']}")
    for ln in _flat(res.get("metrics", {})):
        out.append(f"  - {ln}")
    return out


def _clean(text: str) -> str:
    """The repository rule for markdown: no long dashes, double dashes or triple dashes."""
    for bad in ("\u2014", "\u2013", "---", "--"):
        text = text.replace(bad, ", " if bad in ("\u2014", "\u2013") else "-")
    return text


def summarize(folders: List[str], out_path: str) -> str:
    """Read every envelope JSON in the folders and write RESULTS.md. Returns the text."""
    found: List[Dict] = []
    for fo in folders:
        for p in sorted(glob.glob(os.path.join(fo, "*.json"))):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(d, dict) and {"kind", "data_source", "metrics"} <= set(d):
                d.setdefault("device_class", "unknown")
                d.setdefault("created", "unknown date")
                found.append(d)
    lines = ["# Results", "",
             "Generated by `python -m aerialtrack summarize`. Synthetic results check that the code behaves as designed. "
             "They are not evidence about real footage or real hardware.", ""]
    real = [d for d in found if d["data_source"] == "real"]
    synth = [d for d in found if d["data_source"] != "real"]
    lines += ["## Results on real data", ""]
    if real:
        for d in real:
            lines += _render_one(d)
    else:
        lines += ["- None yet. Run the steps in docs/LAB_RUNBOOK.md and copy the JSON files into results/real."]
    lines += ["", "## Synthetic results (logic checks only)", ""]
    if synth:
        for d in synth:
            lines += _render_one(d)
    else:
        lines += ["- None yet. Run `python -m aerialtrack labdemo`."]
    text = _clean("\n".join(lines) + "\n")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text
