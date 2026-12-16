"""Detection accuracy used to measure the cost of lower precision.

ap50 is an all point interpolated average precision at IoU 0.5, averaged over classes that
have ground truth. It is NOT the COCO style mAP that Ultralytics prints, so do not compare
these numbers with Ultralytics output. Comparisons between precisions of the same model
under this one metric are valid, which is what a precision study needs.
"""
from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

from aerialtrack.boxes import iou_matrix


def load_yolo_labels(path: str, width: int, height: int) -> np.ndarray:
    """Read a YOLO txt label file. Returns (M, 5): class, x1, y1, x2, y2 in pixels."""
    if not os.path.exists(path):
        return np.zeros((0, 5))
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            c, cx, cy, w, h = int(float(p[0])), *(float(v) for v in p[1:5])
            rows.append([c, (cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def ap50(preds: Sequence[np.ndarray], gts: Sequence[np.ndarray], iou_thr: float = 0.5) -> Dict[str, float]:
    """preds: per image (N, 6) x1 y1 x2 y2 score class. gts: per image (M, 5) class x1 y1 x2 y2."""
    classes = sorted({int(c) for g in gts for c in g[:, 0]})
    aps: Dict[int, float] = {}
    for c in classes:
        n_gt = sum(int((g[:, 0] == c).sum()) for g in gts)
        records: List[Tuple[float, int, int]] = []  # score, image, pred index
        for i, p in enumerate(preds):
            for j in np.where(p[:, 5] == c)[0]:
                records.append((float(p[j, 4]), i, int(j)))
        records.sort(key=lambda r: -r[0])
        used = [np.zeros(int((g[:, 0] == c).sum()), dtype=bool) for g in gts]
        tp = np.zeros(len(records))
        for k, (_s, i, j) in enumerate(records):
            g = gts[i][gts[i][:, 0] == c][:, 1:5]
            if len(g) == 0:
                continue
            ious = iou_matrix(preds[i][j : j + 1, :4], g)[0]
            m = int(np.argmax(ious))
            if ious[m] >= iou_thr and not used[i][m]:
                used[i][m] = True
                tp[k] = 1
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        recall = ctp / max(n_gt, 1)
        precision = ctp / np.maximum(ctp + cfp, 1e-9)
        aps[c] = _average_precision(recall, precision) if len(records) else 0.0
    return {"AP50": float(np.mean(list(aps.values()))) if aps else 0.0, "classes_evaluated": len(aps)}


def agreement(ref: Sequence[np.ndarray], test: Sequence[np.ndarray], score_thr: float = 0.25, iou_thr: float = 0.5) -> Dict[str, float]:
    """How closely a lower precision model reproduces the reference (usually FP32) detections.

    Needs no labels. Treats confident reference detections as truth and reports precision,
    recall and F1 of the test detections against them.
    """
    tp = fp = fn = 0
    for r, t in zip(ref, test):
        # drop boxes that were clipped to a line at the image border: they carry no overlap information
        r = r[(r[:, 4] >= score_thr) & (r[:, 2] - r[:, 0] > 1) & (r[:, 3] - r[:, 1] > 1)]
        t = t[(t[:, 4] >= score_thr) & (t[:, 2] - t[:, 0] > 1) & (t[:, 3] - t[:, 1] > 1)]
        matched = np.zeros(len(r), dtype=bool)
        for row in t[np.argsort(-t[:, 4])] if len(t) else []:
            cand = np.where((r[:, 5] == row[5]) & ~matched)[0]
            if len(cand) and iou_matrix(row[None, :4], r[cand, :4])[0].max() >= iou_thr:
                matched[cand[int(np.argmax(iou_matrix(row[None, :4], r[cand, :4])[0]))]] = True
                tp += 1
            else:
                fp += 1
        fn += int((~matched).sum())
    if tp + fp + fn == 0:  # nothing to find and nothing found
        return {"agree_precision": 1.0, "agree_recall": 1.0, "agree_f1": 1.0}
    p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"agree_precision": p, "agree_recall": rc, "agree_f1": 2 * p * rc / max(p + rc, 1e-9)}
