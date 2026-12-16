"""ByteTrack style multi-object tracker with optional appearance cues.

Reference idea: Zhang et al., "ByteTrack: Multi-Object Tracking by Associating
Every Detection Box" (ECCV 2022). Appearance fusion follows the BoT-SORT
formulation (Aharon et al., 2022): cost = min(IoU distance, halved cosine distance),
with the appearance term gated by proximity and an appearance threshold.
This file is an independent implementation written for this repository.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .boxes import cosine_distance, iou_matrix, xyah_to_xyxy, xyxy_to_xyah
from .config import TrackerConfig
from .kalman import KalmanFilterXYAH


class TrackState:
    TRACKED = 1
    LOST = 2
    REMOVED = 3


class Track:
    def __init__(self, box: np.ndarray, score: float, cls: int, feat: Optional[np.ndarray]):
        self.init_box = np.asarray(box, dtype=np.float64)
        self.score = float(score)
        self.cls = int(cls)
        self.mean: Optional[np.ndarray] = None
        self.cov: Optional[np.ndarray] = None
        self.track_id = 0
        self.state = TrackState.TRACKED
        self.is_activated = False
        self.start_frame = 0
        self.end_frame = 0
        self.curr_feat: Optional[np.ndarray] = None
        self.smooth_feat: Optional[np.ndarray] = None
        if feat is not None:
            self._set_feat(feat, alpha=None)

    @property
    def xyxy(self) -> np.ndarray:
        if self.mean is None:
            return self.init_box
        return xyah_to_xyxy(self.mean[:4])

    def _set_feat(self, feat: np.ndarray, alpha: Optional[float]) -> None:
        feat = np.asarray(feat, dtype=np.float64)
        feat = feat / max(np.linalg.norm(feat), 1e-12)
        self.curr_feat = feat
        if self.smooth_feat is None or alpha is None:
            self.smooth_feat = feat
        else:
            s = alpha * self.smooth_feat + (1.0 - alpha) * feat
            self.smooth_feat = s / max(np.linalg.norm(s), 1e-12)

    def predict(self, kf: KalmanFilterXYAH) -> None:
        mean = self.mean.copy()
        if self.state != TrackState.TRACKED:
            mean[7] = 0.0  # stop height growth while the object is not observed
        self.mean, self.cov = kf.predict(mean, self.cov)

    def activate(self, kf: KalmanFilterXYAH, frame_id: int, track_id: int) -> None:
        self.track_id = track_id
        self.mean, self.cov = kf.initiate(xyxy_to_xyah(self.init_box))
        self.state = TrackState.TRACKED
        self.is_activated = frame_id == 1
        self.start_frame = frame_id
        self.end_frame = frame_id

    def update(self, kf: KalmanFilterXYAH, det: "Track", frame_id: int, alpha: float) -> None:
        self.mean, self.cov = kf.update(self.mean, self.cov, xyxy_to_xyah(det.init_box))
        self.state = TrackState.TRACKED
        self.is_activated = True
        self.score = det.score
        self.cls = det.cls
        self.end_frame = frame_id
        if det.curr_feat is not None:
            self._set_feat(det.curr_feat, alpha)

    def mark_lost(self) -> None:
        self.state = TrackState.LOST

    def mark_removed(self) -> None:
        self.state = TrackState.REMOVED


def linear_assignment(cost: np.ndarray, thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(cost)
    matches, matched_r, matched_c = [], set(), set()
    for r, c in zip(rows, cols):
        if cost[r, c] <= thresh:
            matches.append((int(r), int(c)))
            matched_r.add(int(r))
            matched_c.add(int(c))
    un_r = [i for i in range(cost.shape[0]) if i not in matched_r]
    un_c = [j for j in range(cost.shape[1]) if j not in matched_c]
    return matches, un_r, un_c


class ByteTracker:
    def __init__(self, cfg: Optional[TrackerConfig] = None):
        self.cfg = cfg or TrackerConfig()
        self.kf = KalmanFilterXYAH()
        self.frame_id = 0
        self._next_id = 1
        self.tracked: List[Track] = []
        self.lost: List[Track] = []

    # ---- cost construction -------------------------------------------------
    def _cost(self, tracks: List[Track], dets: List[Track], appearance: bool) -> np.ndarray:
        if not tracks or not dets:
            return np.zeros((len(tracks), len(dets)))
        iou = iou_matrix(np.array([t.xyxy for t in tracks]), np.array([d.init_box for d in dets]))
        iou_dist = 1.0 - iou
        if self.cfg.fuse_score:
            scores = np.array([d.score for d in dets])[None, :]
            iou_dist = 1.0 - iou * scores
        if appearance and self.cfg.with_reid:
            if all(t.smooth_feat is not None for t in tracks) and all(d.curr_feat is not None for d in dets):
                emb = cosine_distance(
                    np.array([t.smooth_feat for t in tracks]), np.array([d.curr_feat for d in dets])
                ) / 2.0
                emb[emb > self.cfg.appearance_thresh] = 1.0
                emb[(1.0 - iou) > self.cfg.proximity_thresh] = 1.0
                return np.minimum(iou_dist, emb)
        return iou_dist

    # ---- main update --------------------------------------------------------
    def update(
        self,
        dets: np.ndarray,
        feats: Optional[np.ndarray] = None,
        classes: Optional[np.ndarray] = None,
    ) -> List[Track]:
        """Advance one frame.

        dets: (N, 5) array of x1, y1, x2, y2, score. feats: (N, D) or None. classes: (N,) or None.
        Returns the activated tracks that were matched in this frame.
        """
        cfg = self.cfg
        self.frame_id += 1
        fid = self.frame_id
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        scores = dets[:, 4]
        classes = np.zeros(len(dets), dtype=int) if classes is None else np.asarray(classes, dtype=int)

        def make(i: int) -> Track:
            return Track(dets[i, :4], dets[i, 4], classes[i], None if feats is None else feats[i])

        hi_idx = np.where(scores >= cfg.track_high_thresh)[0]
        lo_idx = np.where((scores >= cfg.track_low_thresh) & (scores < cfg.track_high_thresh))[0]
        det_hi = [make(i) for i in hi_idx]
        det_lo = [make(i) for i in lo_idx]

        unconfirmed = [t for t in self.tracked if not t.is_activated]
        confirmed = [t for t in self.tracked if t.is_activated]
        pool = confirmed + self.lost
        for t in pool:
            t.predict(self.kf)
        for t in unconfirmed:
            t.predict(self.kf)

        # Stage 1: high score detections against confirmed and lost tracks
        cost = self._cost(pool, det_hi, appearance=True)
        matches, un_trk, un_det = linear_assignment(cost, cfg.match_thresh)
        for ti, di in matches:
            pool[ti].update(self.kf, det_hi[di], fid, cfg.feature_alpha)

        # Stage 2: low score detections against still unmatched, previously tracked tracks
        rem = [pool[i] for i in un_trk if pool[i].state == TrackState.TRACKED]
        cost2 = self._cost(rem, det_lo, appearance=False)
        m2, un_rem, _ = linear_assignment(cost2, cfg.second_match_thresh)
        for ti, di in m2:
            rem[ti].update(self.kf, det_lo[di], fid, cfg.feature_alpha)
        for ti in un_rem:
            rem[ti].mark_lost()

        # Stage 3: unconfirmed tracks against the leftover high score detections
        left = [det_hi[i] for i in un_det]
        cost3 = self._cost(unconfirmed, left, appearance=False)
        m3, un_unc, un_left = linear_assignment(cost3, cfg.unconfirmed_match_thresh)
        for ti, di in m3:
            unconfirmed[ti].update(self.kf, left[di], fid, cfg.feature_alpha)
        for ti in un_unc:
            unconfirmed[ti].mark_removed()

        # Start new tracks
        new_tracks: List[Track] = []
        for j in un_left:
            d = left[j]
            if d.score < cfg.new_track_thresh:
                continue
            d.activate(self.kf, fid, self._next_id)
            self._next_id += 1
            new_tracks.append(d)

        # Age out lost tracks and rebuild the lists from track states
        for t in self.lost:
            if fid - t.end_frame > cfg.track_buffer and t.state == TrackState.LOST:
                t.mark_removed()
        everything = self.tracked + self.lost + new_tracks
        self.tracked = [t for t in everything if t.state == TrackState.TRACKED]
        self.lost = [t for t in everything if t.state == TrackState.LOST]

        return [t for t in self.tracked if t.is_activated and t.end_frame == fid]
