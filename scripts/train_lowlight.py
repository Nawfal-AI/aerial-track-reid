"""Night and thermal detector study: RGB versus infrared versus RGB trained with night augmentation.

Usage (GPU machine, after scripts/prepare_infrared.py llvip ...):
    python scripts/train_lowlight.py DATA_DIR [EPOCHS] [IMGSZ] [DEVICE]

Trains three yolov8n models and evaluates all of them on the infrared AND on a darkened copy of the RGB
validation images:
    rgb_day        trained on normal RGB images
    rgb_night_aug  trained on RGB images with simulated darkening (aerialtrack.lowlight.darken)
    infrared       trained on the infrared images
Each result is written as results/real/lowlight_<name>.json with the envelope of aerialtrack.summary,
data_source real. Copy the files back to the repository and run python -m aerialtrack summarize.

NOT RUN in this repository: it needs a GPU, Ultralytics and the LLVIP images. LLVIP is a street dataset
seen from a fixed camera, not a drone dataset, so the numbers say how much infrared or night augmentation
helps a detector in the dark, not how it performs on a drone at altitude. Say so when quoting them.
"""
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aerialtrack.lowlight import darken  # noqa: E402
from aerialtrack.summary import envelope, save_result  # noqa: E402


def darkened_copy(src_root: str, dst_root: str, gain: float = 0.1) -> None:
    """Copy val images with simulated darkness, labels unchanged."""
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(dst_root, "val", sub), exist_ok=True)
    rng = np.random.default_rng(0)
    for fn in os.listdir(os.path.join(src_root, "val", "images")):
        img = cv2.imread(os.path.join(src_root, "val", "images", fn))
        cv2.imwrite(os.path.join(dst_root, "val", "images", fn), darken(img, gain, rng=rng))
    for fn in os.listdir(os.path.join(src_root, "val", "labels")):
        shutil.copy2(os.path.join(src_root, "val", "labels", fn), os.path.join(dst_root, "val", "labels", fn))


def night_augmented_train(src_root: str, dst_root: str) -> None:
    """Train images at random exposure between 1.0 and 0.05, so the model sees day and night."""
    rng = np.random.default_rng(1)
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(dst_root, "train", sub), exist_ok=True)
    for fn in os.listdir(os.path.join(src_root, "train", "images")):
        img = cv2.imread(os.path.join(src_root, "train", "images", fn))
        gain = float(np.exp(rng.uniform(np.log(0.05), 0.0)))
        cv2.imwrite(os.path.join(dst_root, "train", "images", fn), darken(img, gain, rng=rng))
    for fn in os.listdir(os.path.join(src_root, "train", "labels")):
        shutil.copy2(os.path.join(src_root, "train", "labels", fn), os.path.join(dst_root, "train", "labels", fn))


def write_yaml(path: str, root: str, train_root: str = None) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(root)}\ntrain: train/images\nval: val/images\nnames:\n  0: person\n")


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    data = os.path.abspath(sys.argv[1])
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 640
    device = sys.argv[4] if len(sys.argv) > 4 else "0"
    from ultralytics import YOLO

    rgb, ir = os.path.join(data, "rgb"), os.path.join(data, "ir")
    rgb_dark, rgb_aug = os.path.join(data, "rgb_dark"), os.path.join(data, "rgb_aug")
    darkened_copy(rgb, rgb_dark)
    night_augmented_train(rgb, rgb_aug)
    shutil.copytree(os.path.join(rgb, "val"), os.path.join(rgb_aug, "val"), dirs_exist_ok=True)
    write_yaml(os.path.join(data, "rgb_dark.yaml"), rgb_dark)
    write_yaml(os.path.join(data, "rgb_aug.yaml"), rgb_aug)
    runs = {"rgb_day": os.path.join(data, "rgb.yaml"), "rgb_night_aug": os.path.join(data, "rgb_aug.yaml"), "infrared": os.path.join(data, "ir.yaml")}
    evals = {"rgb_val_day": os.path.join(data, "rgb.yaml"), "rgb_val_dark": os.path.join(data, "rgb_dark.yaml"), "infrared_val": os.path.join(data, "ir.yaml")}
    os.makedirs("results/real", exist_ok=True)
    for name, yaml_path in runs.items():
        model = YOLO("yolov8n.pt")
        model.train(data=yaml_path, epochs=epochs, imgsz=imgsz, device=device, project="runs/lowlight", name=name, patience=15)
        metrics = {}
        for ev_name, ev_yaml in evals.items():
            if name == "infrared" and ev_name != "infrared_val":
                continue          # an infrared model is not evaluated on colour images
            if name != "infrared" and ev_name == "infrared_val":
                continue
            m = model.val(data=ev_yaml, imgsz=imgsz, device=device)
            metrics[ev_name] = {"map50": float(m.box.map50), "map50_95": float(m.box.map)}
        res = envelope(f"lowlight_detector_{name}", metrics, data_source="real", device_class="desktop_gpu", hardware=f"device {device}",
                       notes=f"LLVIP (fixed street camera, not a drone), yolov8n, {epochs} epochs, imgsz {imgsz}. Darkening is simulated for rgb_val_dark.")
        print(save_result(res, "results/real", f"lowlight_{name}"))


if __name__ == "__main__":
    main()
