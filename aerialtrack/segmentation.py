"""Instance segmentation support: pseudo masks from boxes, mask metrics and YOLO segmentation labels.

Why masks at all: a box around a person on a drone image contains a lot of background, and background
pollutes appearance features for re-identification and makes ground footprints less precise. A mask
gives a tighter foot point and a cleaner crop. Hand made masks are expensive, so the usual route is to
generate pseudo masks from existing boxes and then check them against a small set of hand made masks.

Back ends:
  grabcut_mask     OpenCV GrabCut inside the box. Runs on CPU and is tested here. Works when the object
                   differs in colour from its surroundings, struggles with camouflage and tiny objects.
  SamBackend       Segment Anything through Ultralytics, prompted with the box. NOT RUN in this repository
                   (needs weights and ideally a GPU). It is the better quality option.

The pseudo mask quality is measured, never assumed: compare_masks gives mean IoU against hand made masks.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------------------- metrics
def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def compare_masks(pred: Sequence[np.ndarray], gt: Sequence[np.ndarray]) -> Dict[str, float]:
    """Pairwise comparison of pseudo masks with hand made masks (same order)."""
    if len(pred) != len(gt) or len(pred) == 0:
        raise ValueError("need the same non zero number of masks")
    ious = np.array([mask_iou(p, g) for p, g in zip(pred, gt)])
    return {"n": int(len(ious)), "mean_iou": float(ious.mean()), "median_iou": float(np.median(ious)),
            "frac_iou_ge_0.5": float((ious >= 0.5).mean()), "frac_iou_ge_0.75": float((ious >= 0.75).mean())}


def box_to_mask(shape_hw: Tuple[int, int], box_xyxy: Sequence[float]) -> np.ndarray:
    """The trivial baseline: the box itself as a mask. A pseudo mask method must beat this."""
    m = np.zeros(shape_hw, dtype=bool)
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    m[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)] = True
    return m


# ----------------------------------------------------------------------------- GrabCut
def grabcut_mask(img_bgr: np.ndarray, box_xyxy: Sequence[float], iters: int = 5, pad: float = 0.25, min_side: int = 6) -> np.ndarray:
    """Foreground mask for one box. The work is done on a padded crop, the result is full image size.

    Pixels outside the box are marked sure background, a small core inside the box is marked probable
    foreground, the rest of the box is probable background so the colour models can separate them.
    Falls back to the box if the box is tiny or GrabCut fails or returns an empty mask.
    """
    import cv2

    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
    y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
    bw, bh = x2 - x1, y2 - y1
    out = np.zeros((H, W), dtype=bool)
    if bw < min_side or bh < min_side:
        return box_to_mask((H, W), (x1, y1, x2, y2))
    px, py = bw * pad, bh * pad
    cx1, cy1, cx2, cy2 = int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(W, x2 + px)), int(min(H, y2 + py))
    crop = np.ascontiguousarray(img_bgr[cy1:cy2, cx1:cx2])
    gc = np.full(crop.shape[:2], cv2.GC_BGD, dtype=np.uint8)
    bx1, by1, bx2, by2 = int(x1 - cx1), int(y1 - cy1), int(x2 - cx1), int(y2 - cy1)
    gc[by1:by2, bx1:bx2] = cv2.GC_PR_BGD
    mx, my = int(bw * 0.25), int(bh * 0.2)
    gc[by1 + my : by2 - my, bx1 + mx : bx2 - mx] = cv2.GC_PR_FGD
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(crop, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return box_to_mask((H, W), (x1, y1, x2, y2))
    fg = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    # keep the largest connected component, then never leave the box
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if n > 1:
        fg = lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    box_m = np.zeros_like(fg)
    box_m[by1:by2, bx1:bx2] = True
    fg &= box_m
    if fg.sum() < 0.05 * max(bw * bh, 1.0):
        return box_to_mask((H, W), (x1, y1, x2, y2))
    out[cy1:cy2, cx1:cx2] = fg
    return out


def masks_from_boxes(img_bgr: np.ndarray, boxes_xyxy: np.ndarray, backend: str = "grabcut", sam: Optional["SamBackend"] = None) -> List[np.ndarray]:
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    if backend == "grabcut":
        return [grabcut_mask(img_bgr, b) for b in boxes]
    if backend == "sam":
        return (sam or SamBackend()).masks_from_boxes(img_bgr, boxes)
    raise ValueError(f"unknown backend {backend}")


class SamBackend:
    """Segment Anything via Ultralytics, box prompted. NOT RUN in this repository.

    Needs: pip install ultralytics, and weights such as sam_b.pt (downloaded on first use by Ultralytics).
    """

    def __init__(self, weights: str = "sam_b.pt", device: Optional[str] = None):
        from ultralytics import SAM  # pragma: no cover

        self.model = SAM(weights)
        self.device = device

    def masks_from_boxes(self, img_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> List[np.ndarray]:  # pragma: no cover
        if len(boxes_xyxy) == 0:
            return []
        kw = {"device": self.device} if self.device else {}
        r = self.model.predict(img_bgr, bboxes=np.asarray(boxes_xyxy).tolist(), verbose=False, **kw)[0]
        return [m.astype(bool) for m in r.masks.data.cpu().numpy()]


# ----------------------------------------------------------------------------- polygons and labels
def mask_to_polygon(mask: np.ndarray, epsilon_frac: float = 0.01, min_points: int = 3) -> Optional[np.ndarray]:
    """Largest outer contour of a mask as an (N, 2) pixel polygon, or None for an empty mask."""
    import cv2

    cnts, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    eps = epsilon_frac * cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    if len(approx) < min_points:
        approx = c.reshape(-1, 2)
    return approx.astype(np.float64) if len(approx) >= min_points else None


def polygon_to_mask(shape_hw: Tuple[int, int], poly: np.ndarray) -> np.ndarray:
    import cv2

    m = np.zeros(shape_hw, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly)).astype(np.int32)], 1)
    return m.astype(bool)


def yolo_seg_line(cls: int, poly_px: np.ndarray, w: int, h: int) -> str:
    """One YOLO segmentation label line: class x1 y1 x2 y2 ... all normalised."""
    pts = np.asarray(poly_px, np.float64).copy()
    pts[:, 0] = np.clip(pts[:, 0] / w, 0, 1)
    pts[:, 1] = np.clip(pts[:, 1] / h, 0, 1)
    return f"{int(cls)} " + " ".join(f"{v:.6f}" for v in pts.reshape(-1))


def parse_yolo_seg_line(line: str, w: int, h: int) -> Tuple[int, np.ndarray]:
    p = line.split()
    pts = np.array(p[1:], dtype=np.float64).reshape(-1, 2)
    pts[:, 0] *= w
    pts[:, 1] *= h
    return int(p[0]), pts


def yolo_det_to_seg(img_bgr: np.ndarray, det_lines: Sequence[str], backend: str = "grabcut", sam: Optional[SamBackend] = None) -> List[str]:
    """Turn YOLO detection label lines (cls cx cy w h, normalised) into YOLO segmentation lines."""
    H, W = img_bgr.shape[:2]
    cls, boxes = [], []
    for ln in det_lines:
        p = ln.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *[float(v) for v in p[1:5]]
        cls.append(c)
        boxes.append([(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H])
    if not boxes:
        return []
    out = []
    for c, m in zip(cls, masks_from_boxes(img_bgr, np.array(boxes), backend, sam)):
        poly = mask_to_polygon(m)
        if poly is not None:
            out.append(yolo_seg_line(c, poly, W, H))
    return out


def convert_labels_folder(image_dir: str, label_dir: str, out_label_dir: str, backend: str = "grabcut",
                          exts: Sequence[str] = (".jpg", ".jpeg", ".png"), limit: Optional[int] = None) -> Dict[str, int]:
    """Whole folder: detection labels in, segmentation labels out. Images are read, never modified."""
    import cv2

    os.makedirs(out_label_dir, exist_ok=True)
    sam = SamBackend() if backend == "sam" else None
    stats = {"images": 0, "objects": 0, "skipped": 0}
    for fn in sorted(os.listdir(image_dir)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() not in exts:
            continue
        lp = os.path.join(label_dir, stem + ".txt")
        img = cv2.imread(os.path.join(image_dir, fn))
        if img is None or not os.path.exists(lp):
            stats["skipped"] += 1
            continue
        with open(lp, "r", encoding="utf-8") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        seg = yolo_det_to_seg(img, lines, backend, sam)
        with open(os.path.join(out_label_dir, stem + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(seg) + ("\n" if seg else ""))
        stats["images"] += 1
        stats["objects"] += len(seg)
        if limit and stats["images"] >= limit:
            break
    return stats


# ----------------------------------------------------------------------------- use of masks downstream
def masked_crop(img_bgr: np.ndarray, mask: np.ndarray, box_xyxy: Sequence[float], fill: int = 0) -> np.ndarray:
    """Crop of a box with the background replaced, for cleaner appearance features."""
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1, y1 = max(x1, 0), max(y1, 0)
    crop = img_bgr[y1:y2, x1:x2].copy()
    m = mask[y1:y2, x1:x2]
    crop[~m] = fill
    return crop


def foot_point(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    """Lowest mask row and the mean x of the pixels in the bottom few rows. Used for ground geolocation."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    ymax = ys.max()
    sel = ys >= ymax - max(1, int(0.03 * (ymax - ys.min() + 1)))
    return float(xs[sel].mean()), float(ymax)
