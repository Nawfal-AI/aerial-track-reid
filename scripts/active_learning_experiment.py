"""Active learning on a real detector: random versus uncertainty versus hybrid selection.

Usage (GPU machine, VisDrone2019-DET already downloaded and converted by Ultralytics):
    python scripts/active_learning_experiment.py TRAIN_IMAGES TRAIN_LABELS VAL_YAML [INIT] [BATCH] [ROUNDS] [EPOCHS] [SEEDS] [DEVICE]
Defaults: INIT 300, BATCH 300, ROUNDS 4, EPOCHS 25, SEEDS 3, DEVICE 0

    TRAIN_IMAGES / TRAIN_LABELS   folders of the full labeled training pool, treated as unlabeled until selected
    VAL_YAML                       an Ultralytics dataset yaml whose val split is the fixed evaluation set

Each round trains yolov8n (from COCO weights) on the images selected so far and evaluates mAP50 on the
validation set. Uncertainty is the mean binary entropy of detection scores at conf 0.05. Diversity features
are 4 bin colour histograms plus a 16 by 16 grayscale thumbnail of each whole image (cheap, crude).
Results: results/real/active_learning_<strategy>_seed<k>.json and a combined active_learning_real.json.

NOT RUN in this repository. It is slow: strategies x seeds x (ROUNDS + 1) training runs. Start with
SEEDS 1 and fewer epochs to check it works, then scale up. The honest claim at the end is a paired
difference with its standard error across seeds, never a single curve.
"""
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aerialtrack.active import run_pool_experiment, score_images  # noqa: E402
from aerialtrack.reid import HistogramEmbedder  # noqa: E402
from aerialtrack.summary import envelope, save_result  # noqa: E402

STRATEGIES = ("random", "uncertainty", "hybrid")


def image_features(paths):
    emb = HistogramEmbedder(bins=4, margin=0.0)
    feats = []
    for p in paths:
        img = cv2.imread(p)
        h, w = img.shape[:2]
        hist = emb.embed(img, np.array([[0, 0, w, h]], float))[0]
        thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (16, 16)).astype(np.float64).ravel() / 255.0
        feats.append(np.r_[hist, (thumb - thumb.mean()) / (thumb.std() + 1e-6) / 16.0])
    return np.array(feats)


def build_subset(images, label_dir, indices, out_dir, val_yaml):
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(os.path.join(out_dir, "train", "images"))
    os.makedirs(os.path.join(out_dir, "train", "labels"))
    for i in indices:
        src = images[i]
        stem = os.path.splitext(os.path.basename(src))[0]
        os.symlink(os.path.abspath(src), os.path.join(out_dir, "train", "images", os.path.basename(src)))
        lp = os.path.join(label_dir, stem + ".txt")
        if os.path.exists(lp):
            shutil.copy2(lp, os.path.join(out_dir, "train", "labels", stem + ".txt"))
    import yaml

    with open(val_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["train"] = os.path.abspath(os.path.join(out_dir, "train", "images"))
    ypath = os.path.join(out_dir, "data.yaml")
    with open(ypath, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return ypath


def main() -> None:
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    img_dir, lab_dir, val_yaml = sys.argv[1:4]
    a = sys.argv[4:]
    init, batch, rounds, epochs, seeds = (int(a[i]) if len(a) > i else d for i, d in enumerate((300, 300, 4, 25, 3)))
    device = a[5] if len(a) > 5 else "0"
    from ultralytics import YOLO

    images = sorted(os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    feats = image_features(images)
    state = {"model": None}

    def train_and_eval(indices):
        ypath = build_subset(images, lab_dir, indices, "runs/al_subset", val_yaml)
        model = YOLO("yolov8n.pt")
        model.train(data=ypath, epochs=epochs, imgsz=640, device=device, project="runs/al", name="r", exist_ok=True, verbose=False, plots=False)
        state["model"] = model
        return float(model.val(data=ypath, imgsz=640, device=device, verbose=False).box.map50)

    def score_pool(indices):
        res = state["model"].predict([images[i] for i in indices], conf=0.05, imgsz=640, device=device, verbose=False, stream=True)
        return score_images([r.boxes.conf.cpu().numpy() for r in res])

    allruns = []
    for seed in range(seeds):
        for s in STRATEGIES:
            r = run_pool_experiment(s, len(images), feats, train_and_eval, score_pool, init, batch, rounds, seed)
            allruns.append(r)
            print(r)
            save_result(envelope(f"active_learning_{s}_seed{seed}", r, data_source="real", device_class="desktop_gpu", hardware=f"device {device}",
                                 notes=f"yolov8n, {epochs} epochs per round, pool {len(images)} images, init {init}, batch {batch}."), "results/real", f"active_learning_{s}_seed{seed}")
    summary = {}
    for s in STRATEGIES:
        c = np.array([r["map50"] for r in allruns if r["strategy"] == s])
        summary[s] = {"mean_map50_per_round": c.mean(0).tolist(), "n_labeled": [r for r in allruns if r["strategy"] == s][0]["n_labeled"], "seeds": int(len(c))}
    base = np.array([np.mean(r["map50"]) for r in allruns if r["strategy"] == "random"])
    for s in STRATEGIES[1:]:
        d = np.array([np.mean(r["map50"]) for r in allruns if r["strategy"] == s]) - base
        summary[s]["paired_vs_random"] = {"mean_diff": float(d.mean()), "std_error": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None}
    save_result(envelope("active_learning_real", summary, data_source="real", device_class="desktop_gpu", hardware=f"device {device}"), "results/real", "active_learning_real")


if __name__ == "__main__":
    main()
