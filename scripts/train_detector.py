"""Fine-tune a YOLOv8 detector on VisDrone2019-DET with Ultralytics (AGPL-3.0 licensed).

Usage:
    python scripts/train_detector.py [WEIGHTS] [EPOCHS] [IMGSZ] [BATCH] [DEVICE]
Defaults: yolov8s.pt 100 1280 8 0

Ultralytics ships a VisDrone.yaml that downloads VisDrone2019-DET and converts the labels
to YOLO format on first use. Check the licence terms of the dataset before redistributing anything.
Small objects need resolution, so the default image size is 1280. Lower BATCH if you run out of GPU memory.
Training is not executed in the CI of this repository because it needs a GPU and the dataset.
"""
import sys


def main() -> None:
    weights = sys.argv[1] if len(sys.argv) > 1 else "yolov8s.pt"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 1280
    batch = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    device = sys.argv[5] if len(sys.argv) > 5 else "0"
    from ultralytics import YOLO

    model = YOLO(weights)
    model.train(data="VisDrone.yaml", epochs=epochs, imgsz=imgsz, batch=batch, device=device,
                project="runs/detector", name="visdrone", close_mosaic=10, patience=30)
    metrics = model.val()
    print("mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    main()
