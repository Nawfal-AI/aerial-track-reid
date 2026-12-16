"""Tracking metrics (MOTA, IDF1, ID switches) and re-ID metrics (CMC rank-k, mAP).

The MOT metrics here are compact implementations intended for fast iteration and tests.
For numbers you publish, also run TrackEval (see scripts/run_trackeval.py), which is the
reference implementation and additionally reports HOTA.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .boxes import iou_matrix

# A row is (frame, id, x1, y1, x2, y2)
Rows = Sequence[Tuple[int, int, float, float, float, float]]


def _by_frame(rows: Rows) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    ids, boxes = defaultdict(list), defaultdict(list)
    for f, i, x1, y1, x2, y2 in rows:
        ids[int(f)].append(int(i))
        boxes[int(f)].append((x1, y1, x2, y2))
    return {f: (np.array(ids[f]), np.array(boxes[f], dtype=np.float64)) for f in ids}


def evaluate_mot(gt_rows: Rows, pred_rows: Rows, iou_thr: float = 0.5) -> Dict[str, float]:
    gt, pr = _by_frame(gt_rows), _by_frame(pred_rows)
    frames = sorted(set(gt) | set(pr))
    fn = fp = idsw = tp = n_gt = n_pred = 0
    last_match: Dict[int, int] = {}
    prev_pairs: Dict[int, int] = {}
    overlap: Dict[Tuple[int, int], int] = defaultdict(int)
    gt_total: Dict[int, int] = defaultdict(int)
    pr_total: Dict[int, int] = defaultdict(int)

    for f in frames:
        g_ids, g_box = gt.get(f, (np.zeros(0, int), np.zeros((0, 4))))
        p_ids, p_box = pr.get(f, (np.zeros(0, int), np.zeros((0, 4))))
        n_gt += len(g_ids)
        n_pred += len(p_ids)
        for gi in g_ids:
            gt_total[int(gi)] += 1
        for pi in p_ids:
            pr_total[int(pi)] += 1
        iou = iou_matrix(g_box, p_box)
        for a in range(len(g_ids)):
            for b in range(len(p_ids)):
                if iou[a, b] >= iou_thr:
                    overlap[(int(g_ids[a]), int(p_ids[b]))] += 1

        matched_g, matched_p, pairs = set(), set(), []
        # keep matches from the previous frame when they are still valid (continuity rule)
        g_pos = {int(g): k for k, g in enumerate(g_ids)}
        p_pos = {int(p): k for k, p in enumerate(p_ids)}
        for g, p in prev_pairs.items():
            if g in g_pos and p in p_pos and iou[g_pos[g], p_pos[p]] >= iou_thr:
                pairs.append((g_pos[g], p_pos[p]))
                matched_g.add(g_pos[g])
                matched_p.add(p_pos[p])
        rem_g = [k for k in range(len(g_ids)) if k not in matched_g]
        rem_p = [k for k in range(len(p_ids)) if k not in matched_p]
        if rem_g and rem_p:
            sub = iou[np.ix_(rem_g, rem_p)]
            r, c = linear_sum_assignment(-sub)
            for a, b in zip(r, c):
                if sub[a, b] >= iou_thr:
                    pairs.append((rem_g[a], rem_p[b]))
                    matched_g.add(rem_g[a])
                    matched_p.add(rem_p[b])
        tp += len(pairs)
        fn += len(g_ids) - len(pairs)
        fp += len(p_ids) - len(pairs)
        prev_pairs = {}
        for a, b in pairs:
            g, p = int(g_ids[a]), int(p_ids[b])
            if g in last_match and last_match[g] != p:
                idsw += 1
            last_match[g] = p
            prev_pairs[g] = p

    # IDF1: best one to one assignment between ground truth and predicted identities
    g_list, p_list = sorted(gt_total), sorted(pr_total)
    idtp = 0
    if g_list and p_list:
        m = np.zeros((len(g_list), len(p_list)))
        gi = {g: k for k, g in enumerate(g_list)}
        pi = {p: k for k, p in enumerate(p_list)}
        for (g, p), c in overlap.items():
            m[gi[g], pi[p]] = c
        r, c = linear_sum_assignment(-m)
        idtp = int(m[r, c].sum())
    idfn, idfp = n_gt - idtp, n_pred - idtp
    idf1 = 2 * idtp / max(2 * idtp + idfp + idfn, 1)
    return {
        "MOTA": 1.0 - (fn + fp + idsw) / max(n_gt, 1),
        "IDF1": idf1,
        "IDSW": idsw,
        "FN": fn,
        "FP": fp,
        "recall": tp / max(n_gt, 1),
        "precision": tp / max(n_pred, 1),
        "num_gt": n_gt,
        "num_pred": n_pred,
        "gt_ids": len(g_list),
        "pred_ids": len(p_list),
    }


def cmc_map(
    q_feat: np.ndarray, q_ids: np.ndarray, q_cams: np.ndarray,
    g_feat: np.ndarray, g_ids: np.ndarray, g_cams: np.ndarray,
    topk: Sequence[int] = (1, 5, 10),
) -> Dict[str, float]:
    """Standard re-ID evaluation. Gallery items with the same id AND camera as the query are ignored."""
    q_feat = q_feat / np.maximum(np.linalg.norm(q_feat, axis=1, keepdims=True), 1e-12)
    g_feat = g_feat / np.maximum(np.linalg.norm(g_feat, axis=1, keepdims=True), 1e-12)
    sim = q_feat @ g_feat.T
    aps, cmc_hits, valid = [], np.zeros(max(topk)), 0
    for i in range(len(q_feat)):
        order = np.argsort(-sim[i])
        keep = ~((g_ids[order] == q_ids[i]) & (g_cams[order] == q_cams[i]))
        matches = (g_ids[order][keep] == q_ids[i]).astype(np.float64)
        if matches.sum() == 0:
            continue
        valid += 1
        first = int(np.argmax(matches))
        cmc_hits[first:] += 1
        precision = np.cumsum(matches) / (np.arange(len(matches)) + 1)
        aps.append(float((precision * matches).sum() / matches.sum()))
    out = {"mAP": float(np.mean(aps)) if aps else 0.0, "valid_queries": valid}
    for k in topk:
        out[f"rank{k}"] = float(cmc_hits[k - 1] / max(valid, 1))
    return out
