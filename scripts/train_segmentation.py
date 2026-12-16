"""Train a YOLOv8 instance segmentation model on pseudo mask labels and report mask and box AP.

Usage (GPU machine):
    python scripts/train_segmentation.py DATA_YAML [WEIGHTS] [EPOCHS] [IMGSZ] [DEVICE]
Defaults: yolov8n-seg.pt 50 1280 0

DATA_YAML is a normal Ultralytics dataset file whose label folders hold segmentation lines (class then
polygon points). Build them with scripts/pseudo_masks.py. NOT RUN in this repository.
Writes results/real/segmentation_<weights>.json. Report the pseudo mask quality next to this number, because
training on pseudo masks and validating on pseudo masks only measures agreement with the pseudo labeler.
Validate on the hand made masks.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aerialtrack.summary import envelope, save_result  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    data = sys.argv[1]
    weights = sys.argv[2] if len(sys.argv) > 2 else "yolov8n-seg.pt"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    imgsz = int(sys.argv[4]) if len(sys.argv) > 4 else 1280
    device = sys.argv[5] if len(sys.argv) > 5 else "0"
    from ultralytics import YOLO

    model = YOLO(weights)
    model.train(data=data, epochs=epochs, imgsz=imgsz, device=device, project="runs/segment", name="pseudo", patience=20)
    m = model.val(data=data, imgsz=imgsz, device=device)
    res = envelope("segmentation_model", {"box_map50": float(m.box.map50), "mask_map50": float(m.seg.map50), "mask_map50_95": float(m.seg.map)},
                   data_source="real", device_class="desktop_gpu", hardware=f"device {device}", notes=f"{weights}, {epochs} epochs, imgsz {imgsz}, trained on pseudo masks.")
    print(save_result(res, "results/real", "segmentation_" + os.path.splitext(os.path.basename(weights))[0]))


if __name__ == "__main__":
    main()
