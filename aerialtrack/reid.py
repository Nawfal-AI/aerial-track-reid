"""Appearance embedding extractors, identity gallery and gallery based identity recovery."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .config import ReIDConfig


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


# --------------------------------------------------------------------------- embedders
class HistogramEmbedder:
    """Dependency free appearance descriptor: spatial colour histograms.

    The crop is split into a top and a bottom half (roughly torso and legs for a
    standing person seen from above at an oblique angle) and a coarse RGB
    histogram is computed for each half. The square root gives a Hellinger style
    kernel. This is a baseline and a test double, not a replacement for a learned
    re-ID network.
    """

    def __init__(self, bins: int = 4, margin: float = 0.15):
        self.bins = bins
        self.margin = margin
        self.dim = 2 * bins**3

    def _hist(self, patch: np.ndarray) -> np.ndarray:
        if patch.size == 0:
            return np.zeros(self.bins**3)
        q = (patch.reshape(-1, 3).astype(np.int64) * self.bins) // 256
        idx = q[:, 0] * self.bins * self.bins + q[:, 1] * self.bins + q[:, 2]
        h = np.bincount(idx, minlength=self.bins**3).astype(np.float64)
        return np.sqrt(h / max(h.sum(), 1.0))

    def embed(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        H, W = frame.shape[:2]
        out = np.zeros((len(boxes), self.dim))
        for i, b in enumerate(np.asarray(boxes).reshape(-1, 4)):
            x1, y1, x2, y2 = b
            mw, mh = (x2 - x1) * self.margin, (y2 - y1) * self.margin
            x1, x2 = int(max(0, x1 + mw)), int(min(W, x2 - mw))
            y1, y2 = int(max(0, y1 + mh)), int(min(H, y2 - mh))
            crop = frame[y1:y2, x1:x2]
            mid = crop.shape[0] // 2
            out[i] = np.r_[self._hist(crop[:mid]), self._hist(crop[mid:])]
        return l2_normalize(out)


class OnnxReIDEmbedder:
    """Runs an exported re-ID network (for example OSNet) with ONNX Runtime.

    Expected model input: float32 (N, 3, H, W) RGB, ImageNet normalised.
    Expected model output: (N, D) feature vectors.
    """

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_path: str, input_hw: Tuple[int, int] = (256, 128), providers: Optional[Sequence[str]] = None):
        import onnxruntime as ort

        self.session = ort.InferenceSession(model_path, providers=list(providers or ["CPUExecutionProvider"]))
        self.input_name = self.session.get_inputs()[0].name
        self.hw = tuple(input_hw)
        self.dim = int(self.session.get_outputs()[0].shape[-1])

    def _prep(self, crop: np.ndarray) -> np.ndarray:
        import cv2

        if crop.size == 0:
            crop = np.zeros((self.hw[0], self.hw[1], 3), dtype=np.uint8)
        crop = cv2.resize(crop, (self.hw[1], self.hw[0]), interpolation=cv2.INTER_LINEAR)
        rgb = crop[:, :, ::-1].astype(np.float32) / 255.0  # frames are BGR (OpenCV)
        rgb = (rgb - self.MEAN) / self.STD
        return rgb.transpose(2, 0, 1)

    def embed(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        H, W = frame.shape[:2]
        crops = []
        for b in np.asarray(boxes).reshape(-1, 4):
            x1, y1, x2, y2 = int(max(0, b[0])), int(max(0, b[1])), int(min(W, b[2])), int(min(H, b[3]))
            crops.append(self._prep(frame[y1:y2, x1:x2]))
        if not crops:
            return np.zeros((0, self.dim))
        batch = np.stack(crops).astype(np.float32)
        feats = self.session.run(None, {self.input_name: batch})[0]
        return l2_normalize(feats.astype(np.float64))


def build_embedder(cfg: Dict):
    kind = (cfg or {}).get("type", "histogram")
    if kind == "histogram":
        return HistogramEmbedder(bins=int(cfg.get("bins", 4)))
    if kind == "onnx":
        return OnnxReIDEmbedder(cfg["model"], tuple(cfg.get("input_hw", (256, 128))), cfg.get("providers"))
    raise ValueError(f"Unknown embedder type: {kind}")


# --------------------------------------------------------------------------- gallery
@dataclass
class GalleryHit:
    gid: int
    sim: float
    last_seen: int


class IdentityGallery:
    """Stores one L2-normalised feature per identity and answers nearest neighbour queries.

    Uses a FAISS inner product index when available (cosine similarity on normalised
    vectors) and falls back to NumPy otherwise. Identity counts per scene are small,
    so the exact search is cheap; FAISS keeps the same interface usable at larger scale.
    """

    def __init__(self, dim: int, alpha: float = 0.9, use_faiss: bool = True):
        self.dim = dim
        self.alpha = alpha
        self.feats: Dict[int, np.ndarray] = {}
        self.last_seen: Dict[int, int] = {}
        self._index = None
        self._index_ids: List[int] = []
        self._dirty = True
        self._faiss = None
        if use_faiss:
            try:
                import faiss  # type: ignore

                self._faiss = faiss
            except ImportError:
                self._faiss = None

    @property
    def backend(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    def __len__(self) -> int:
        return len(self.feats)

    def update(self, gid: int, feat: np.ndarray, frame_id: int) -> None:
        feat = l2_normalize(np.asarray(feat, dtype=np.float64))
        if gid in self.feats:
            self.feats[gid] = l2_normalize(self.alpha * self.feats[gid] + (1.0 - self.alpha) * feat)
        else:
            self.feats[gid] = feat
        self.last_seen[gid] = frame_id
        self._dirty = True

    def _rebuild(self) -> None:
        self._index_ids = list(self.feats.keys())
        mat = np.stack([self.feats[g] for g in self._index_ids]).astype(np.float32)
        if self._faiss is not None:
            self._index = self._faiss.IndexFlatIP(self.dim)
            self._index.add(mat)
        else:
            self._index = mat
        self._dirty = False

    def search(self, query: np.ndarray, exclude: Set[int], frame_id: int, max_gap: int, k: int = 10) -> List[GalleryHit]:
        if not self.feats:
            return []
        if self._dirty:
            self._rebuild()
        q = l2_normalize(np.asarray(query, dtype=np.float32)).reshape(1, -1)
        n = len(self._index_ids)
        if self._faiss is not None:
            sims, idx = self._index.search(q, n)
            sims, idx = sims[0], idx[0]
        else:
            sims_all = (self._index @ q[0]).astype(np.float64)
            idx = np.argsort(-sims_all)
            sims = sims_all[idx]
        hits = []
        for s, i in zip(sims, idx):
            if i < 0:
                continue
            gid = self._index_ids[int(i)]
            if gid in exclude or frame_id - self.last_seen[gid] > max_gap:
                continue
            hits.append(GalleryHit(gid, float(s), self.last_seen[gid]))
            if len(hits) >= k:
                break
        return hits


# --------------------------------------------------------------------------- linker
class ReIDLinker:
    """Maps short lived tracker ids to long lived identities.

    A new local track is observed for `confirm_frames` frames. Its mean appearance
    is then matched against identities that are not currently visible. A match above
    `sim_thresh` reuses the old identity, otherwise a new identity is created.
    Tracks are not reported until they have an identity, so no id switch is produced
    when an identity is recovered. The price is `confirm_frames` of latency for new objects.
    """

    def __init__(self, cfg: ReIDConfig, dim: int):
        self.cfg = cfg
        self.gallery = IdentityGallery(dim, alpha=cfg.gallery_alpha, use_faiss=cfg.use_faiss)
        self.local2gid: Dict[int, int] = {}
        self.gid2local: Dict[int, int] = {}          # which local track currently owns each identity
        self.duplicate_rows_dropped = 0              # filled by the pipeline safety net, expected to stay 0
        self._pending: Dict[int, Tuple[int, np.ndarray]] = {}
        self._next_gid = 1
        self.relinks: List[Tuple[int, int, int, float]] = []  # frame, local id, recovered gid, similarity

    def update(self, frame_id: int, tracks) -> Dict[int, int]:
        out: Dict[int, int] = {}
        active = {self.local2gid[t.track_id] for t in tracks if t.track_id in self.local2gid}
        for t in tracks:
            if t.curr_feat is None:
                continue
            lid = t.track_id
            if lid in self.local2gid:
                gid = self.local2gid[lid]
                self.gallery.update(gid, t.smooth_feat, frame_id)
                out[lid] = gid
                continue
            cnt, acc = self._pending.get(lid, (0, np.zeros_like(t.curr_feat)))
            cnt, acc = cnt + 1, acc + t.curr_feat
            self._pending[lid] = (cnt, acc)
            if cnt < self.cfg.confirm_frames:
                continue
            q = l2_normalize(acc)
            hits = self.gallery.search(q, active, frame_id, self.cfg.max_gap_frames)
            if hits and hits[0].sim >= self.cfg.sim_thresh:
                gid = hits[0].gid
                self.relinks.append((frame_id, lid, gid, hits[0].sim))
            else:
                gid = self._next_gid
                self._next_gid += 1
            # One identity, one local track. If the identity is still bound to a local track that is lost
            # (absent from this frame), that old track gives it up and must earn an identity again if the
            # tracker recovers it. Without this, two tracks could report the same identity in one frame.
            prev = self.gid2local.get(gid)
            if prev is not None and prev != lid:
                self.local2gid.pop(prev, None)
                self._pending.pop(prev, None)
            self.local2gid[lid] = gid
            self.gid2local[gid] = lid
            active.add(gid)
            self.gallery.update(gid, q, frame_id)
            del self._pending[lid]
            out[lid] = gid
        return out
