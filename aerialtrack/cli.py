"""Command line interface. Run with: python -m aerialtrack <command> ...

Commands:
  demo      synthetic end to end run comparing tracker variants (no data or GPU needed)
  track     run the full pipeline on a video file or an image folder
  evalmot   score a MOTChallenge format prediction file against a VisDrone-MOT annotation file
  evalreid  CMC and mAP for a re-ID embedder on query and gallery folders
  labdemo   run every CPU only experiment (low light, active learning, drift, VLM mock, geometry, privacy,
            segmentation, tracking) and write synthetic result files
  summarize turn result files into a plain bullet list (RESULTS.md)
  privacy   blur a video outside a polygon with the Python filter (no GStreamer needed)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace

import numpy as np

from .config import Config, ReIDConfig, TrackerConfig, load_config
from .metrics import cmc_map, evaluate_mot
from .pipeline import run_pipeline, to_eval_rows, write_mot_txt


def _fmt(m: dict) -> str:
    return " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items() if k in ("IDF1", "MOTA", "IDSW", "FN", "FP", "pred_ids"))


def cmd_demo(args) -> int:
    from .reid import HistogramEmbedder
    from .sim import Scenario, SimConfig, SimDetector

    os.makedirs(args.out, exist_ok=True)
    scenario = Scenario(SimConfig(seed=args.seed))
    gt = scenario.gt_rows()
    emb = HistogramEmbedder()
    variants = {
        "bytetrack_baseline": Config(tracker=TrackerConfig(track_buffer=20)),
        "bytetrack_plus_appearance_association": Config(tracker=TrackerConfig(track_buffer=20, with_reid=True)),
        "bytetrack_plus_gallery_relink": Config(
            tracker=TrackerConfig(track_buffer=20, with_reid=True), reid=ReIDConfig(enabled=True)
        ),
    }
    results = {}
    for name, cfg in variants.items():
        rows, linker = run_pipeline(scenario.frames(), SimDetector(scenario), emb, cfg)
        m = evaluate_mot(gt, to_eval_rows(rows))
        m["relinks"] = len(linker.relinks) if linker else 0
        results[name] = m
        write_mot_txt(rows, os.path.join(args.out, f"{name}.txt"))
        print(f"{name:42s} {_fmt(m)} relinks={m['relinks']}")
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote predictions and results.json to {args.out}")
    return 0


def cmd_track(args) -> int:
    from .data import iter_frames
    from .detector import build_detector
    from .reid import build_embedder

    cfg = load_config(args.config)
    detector = build_detector(cfg.detector)
    embedder = build_embedder(cfg.embedder) if (cfg.tracker.with_reid or cfg.reid.enabled) else None
    os.makedirs(args.out, exist_ok=True)
    pre = None
    if args.enhance:
        from .lowlight import adaptive_preprocess

        pre = adaptive_preprocess()
    rows, linker = run_pipeline(iter_frames(args.source), detector, embedder, cfg, preprocess=pre)
    name = os.path.basename(os.path.normpath(args.source)).rsplit(".", 1)[0]
    out_txt = os.path.join(args.out, f"{name}.txt")
    write_mot_txt(rows, out_txt)
    print(f"Wrote {len(rows)} rows to {out_txt}")
    if linker is not None:
        print(f"Identity recoveries: {len(linker.relinks)} (gallery backend: {linker.gallery.backend})")
    if args.video:
        from .viz import render_video

        out_vid = os.path.join(args.out, f"{name}.mp4")
        render_video(iter_frames(args.source), rows, out_vid)
        print(f"Wrote annotated video to {out_vid}")
    return 0


def cmd_evalmot(args) -> int:
    from .data import PERSON_CLASSES, VEHICLE_CLASSES, load_visdrone_mot_gt

    classes = {"person": PERSON_CLASSES, "vehicle": VEHICLE_CLASSES}[args.group]
    gt = load_visdrone_mot_gt(args.gt, classes)
    pred = []
    with open(args.pred, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 6:
                continue
            x, y, w, h = (float(v) for v in p[2:6])
            pred.append((int(p[0]), int(p[1]), x, y, x + w, y + h))
    m = evaluate_mot(gt, pred)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, indent=2))
    return 0


def cmd_evalreid(args) -> int:
    from .data import load_reid_folder
    from .reid import build_embedder
    import cv2

    cfg = load_config(args.config)
    emb = build_embedder(cfg.embedder)

    def feats(paths):
        out = []
        for p in paths:
            img = cv2.imread(p)
            h, w = img.shape[:2]
            out.append(emb.embed(img, np.array([[0, 0, w, h]], dtype=float))[0])
        return np.stack(out)

    qp, qi, qc = load_reid_folder(args.query)
    gp, gi, gc = load_reid_folder(args.gallery)
    res = cmc_map(feats(qp), qi, qc, feats(gp), gi, gc)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, indent=2))
    return 0


def cmd_labdemo(args) -> int:
    from .summary import run_labdemo

    run_labdemo(args.out, only=args.only or None)
    print(f"Synthetic results written to {args.out}. Next: python -m aerialtrack summarize")
    return 0


def cmd_summarize(args) -> int:
    from .summary import summarize

    text = summarize(args.folders, args.out)
    print(f"Wrote {args.out} ({len(text.splitlines())} lines)")
    return 0


def cmd_privacy(args) -> int:
    import cv2

    from .privacy import PrivacyFilter

    poly = np.array([[float(v) for v in p.split(",")] for p in args.polygon.split(";")])
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"cannot open {args.source}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    flt = PrivacyFilter(poly, mode="outside", block=args.block)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(flt.apply(frame))
        n += 1
    out.release()
    print(f"Wrote {n} frames to {args.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="aerialtrack", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="synthetic end to end demo")
    d.add_argument("-o", "--out", default="outputs/demo")
    d.add_argument("-s", "--seed", type=int, default=0)
    d.set_defaults(fn=cmd_demo)

    t = sub.add_parser("track", help="run tracking on a video or image folder")
    t.add_argument("config")
    t.add_argument("source")
    t.add_argument("out")
    t.add_argument("-v", "--video", action="store_true", help="also write an annotated mp4")
    t.add_argument("-e", "--enhance", action="store_true", help="enhance dark frames (auto gamma and CLAHE) before detection")
    t.set_defaults(fn=cmd_track)

    e = sub.add_parser("evalmot", help="score predictions with the built in MOT metrics")
    e.add_argument("gt")
    e.add_argument("pred")
    e.add_argument("-g", "--group", choices=["person", "vehicle"], default="person")
    e.set_defaults(fn=cmd_evalmot)

    r = sub.add_parser("evalreid", help="rank-k and mAP for a re-ID embedder")
    r.add_argument("config")
    r.add_argument("query")
    r.add_argument("gallery")
    r.set_defaults(fn=cmd_evalreid)

    lb = sub.add_parser("labdemo", help="run all CPU only experiments and write synthetic result files")
    lb.add_argument("-o", "--out", default="results/offline")
    lb.add_argument("--only", nargs="*", help="subset of: tracking lowlight active_learning drift vlm_mock geolocation privacy segmentation")
    lb.set_defaults(fn=cmd_labdemo)

    sm = sub.add_parser("summarize", help="write a plain bullet list from result files")
    sm.add_argument("folders", nargs="*", default=["results/real", "results/offline"])
    sm.add_argument("-o", "--out", default="RESULTS.md")
    sm.set_defaults(fn=cmd_summarize)

    pv = sub.add_parser("privacy", help="pixelate a video outside a polygon given as x,y;x,y;...")
    pv.add_argument("source")
    pv.add_argument("out")
    pv.add_argument("polygon")
    pv.add_argument("-b", "--block", type=int, default=16)
    pv.set_defaults(fn=cmd_privacy)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
