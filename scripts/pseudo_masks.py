"""Generate YOLO segmentation labels from YOLO detection labels with pseudo masks.

Usage:
    python scripts/pseudo_masks.py IMAGE_DIR LABEL_DIR OUT_LABEL_DIR [grabcut|sam] [LIMIT]

grabcut runs on a CPU and is covered by tests. sam needs Ultralytics and weights, and was NOT RUN here.
To measure quality, make 30 to 50 hand drawn masks (Label Studio polygon tool), export them as YOLO
segmentation labels, and run:
    python scripts/pseudo_masks.py -c PSEUDO_LABEL_DIR HAND_LABEL_DIR IMAGE_DIR
which writes results/real/pseudo_mask_quality.json.
"""
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aerialtrack.segmentation import compare_masks, convert_labels_folder, parse_yolo_seg_line, polygon_to_mask  # noqa: E402
from aerialtrack.summary import envelope, save_result  # noqa: E402


def compare(pseudo_dir: str, hand_dir: str, image_dir: str) -> None:
    from aerialtrack.segmentation import mask_iou

    pred, gt = [], []
    for fn in sorted(os.listdir(hand_dir)):
        stem = os.path.splitext(fn)[0]
        pp = os.path.join(pseudo_dir, fn)
        img = next((cv2.imread(os.path.join(image_dir, stem + e)) for e in (".jpg", ".png", ".jpeg") if os.path.exists(os.path.join(image_dir, stem + e))), None)
        if img is None or not os.path.exists(pp):
            continue
        H, W = img.shape[:2]
        hand = [polygon_to_mask((H, W), parse_yolo_seg_line(ln, W, H)[1]) for ln in open(os.path.join(hand_dir, fn)).read().splitlines() if ln.strip()]
        auto = [polygon_to_mask((H, W), parse_yolo_seg_line(ln, W, H)[1]) for ln in open(pp).read().splitlines() if ln.strip()]
        for h in hand:     # match each hand mask to the pseudo mask with the best overlap
            if auto:
                pred.append(max(auto, key=lambda a: mask_iou(a, h)))
                gt.append(h)
    r = compare_masks(pred, gt)
    print(json.dumps(r, indent=2))
    print(save_result(envelope("pseudo_mask_quality", {"grabcut_or_sam_vs_hand": r}, data_source="real", device_class="cpu",
                               notes="Pseudo masks compared with hand made masks on real images."), "results/real", "pseudo_mask_quality"))


def main() -> None:
    if len(sys.argv) >= 5 and sys.argv[1] in ("-c", "--compare"):
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
        return
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    backend = sys.argv[4] if len(sys.argv) > 4 else "grabcut"
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    print(convert_labels_folder(sys.argv[1], sys.argv[2], sys.argv[3], backend, limit=limit))


if __name__ == "__main__":
    main()
