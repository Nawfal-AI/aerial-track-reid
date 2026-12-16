"""Active learning: choose which unlabeled images are worth a human's time.

Three families of selection, plus a baseline:

  random       the baseline every other strategy has to beat
  uncertainty  images where the current detector is least sure (score entropy over its detections)
  diversity    k-center greedy over image embeddings, so a batch covers different scenes
  hybrid       shortlist by uncertainty, then k-center inside the shortlist, so the batch is hard AND varied

Uncertainty alone tends to pick near duplicates (ten frames of the same hard crossing). Diversity alone
wastes labels on easy images. The hybrid addresses both and is the usual practical choice.

For detection, a known weakness is that an image with no detections looks maximally certain although it
may hide missed objects. empty_score lets the caller treat such images as moderately uncertain.

The toy experiment at the bottom uses a numpy logistic regression on synthetic points. It demonstrates the
selection logic and the evaluation protocol (learning curves, several seeds). It says nothing about how
much labelling a real detector on VisDrone saves. scripts/active_learning_experiment.py runs the real one.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np


# ----------------------------------------------------------------------------- uncertainty
def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def image_uncertainty(det_scores: Sequence[float], method: str = "mean", empty_score: float = 0.3) -> float:
    """Uncertainty of one image from the confidence scores of its detections (all above the detector's floor).

    mean   average binary entropy of the scores: many borderline boxes means a hard image
    max    the single most borderline box
    sum    total entropy, favours crowded images
    A score of 0.5 is the most uncertain; scores near 0 or 1 contribute almost nothing.
    """
    s = np.asarray(det_scores, dtype=np.float64).reshape(-1)
    if s.size == 0:
        return float(empty_score)
    h = binary_entropy(s)
    if method == "mean":
        return float(h.mean())
    if method == "max":
        return float(h.max())
    if method == "sum":
        return float(h.sum())
    raise ValueError(f"unknown method {method}")


def score_images(per_image_scores: Sequence[Sequence[float]], method: str = "mean", empty_score: float = 0.3) -> np.ndarray:
    return np.array([image_uncertainty(s, method, empty_score) for s in per_image_scores])


# ----------------------------------------------------------------------------- diversity
def kcenter_greedy(features: np.ndarray, k: int, labeled_features: Optional[np.ndarray] = None, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Pick k rows that are far from each other (and from already labeled rows). Returns indices."""
    X = np.asarray(features, dtype=np.float64)
    n = len(X)
    k = min(k, n)
    if k <= 0:
        return np.zeros(0, dtype=int)
    if labeled_features is not None and len(labeled_features):
        L = np.asarray(labeled_features, dtype=np.float64)
        d = np.min(np.linalg.norm(X[:, None, :] - L[None, :, :], axis=2), axis=1)
        picked = []
    else:
        first = int((rng or np.random.default_rng(0)).integers(n))
        picked = [first]
        d = np.linalg.norm(X - X[first], axis=1)
    while len(picked) < k:
        d[picked] = -1.0
        nxt = int(np.argmax(d))
        picked.append(nxt)
        d = np.minimum(d, np.linalg.norm(X - X[nxt], axis=1))
    return np.array(picked, dtype=int)


# ----------------------------------------------------------------------------- selection
STRATEGIES = ("random", "uncertainty", "diversity", "hybrid")


def select_batch(strategy: str, k: int, n_pool: int, rng: np.random.Generator, uncertainty: Optional[np.ndarray] = None,
                 features: Optional[np.ndarray] = None, labeled_features: Optional[np.ndarray] = None, shortlist_mult: int = 5) -> np.ndarray:
    """Indices into the pool of the k items to label next."""
    k = min(k, n_pool)
    if strategy == "random":
        return rng.choice(n_pool, size=k, replace=False)
    if strategy == "uncertainty":
        if uncertainty is None:
            raise ValueError("uncertainty scores required")
        return np.argsort(-np.asarray(uncertainty), kind="stable")[:k]
    if strategy == "diversity":
        if features is None:
            raise ValueError("features required")
        return kcenter_greedy(features, k, labeled_features, rng)
    if strategy == "hybrid":
        if uncertainty is None or features is None:
            raise ValueError("uncertainty scores and features required")
        short = np.argsort(-np.asarray(uncertainty), kind="stable")[: min(n_pool, k * shortlist_mult)]
        lf = labeled_features
        sub = kcenter_greedy(np.asarray(features)[short], k, lf, rng)
        return short[sub]
    raise ValueError(f"unknown strategy {strategy}")


# ----------------------------------------------------------------------------- toy experiment
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class LogReg:
    """Tiny L2 regularised logistic regression (Newton steps), enough for the toy experiment."""

    def __init__(self, l2: float = 1e-2, iters: int = 25):
        self.l2, self.iters, self.w = l2, iters, None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogReg":
        Xb = np.c_[X, np.ones(len(X))]
        w = np.zeros(Xb.shape[1])
        for _ in range(self.iters):
            p = _sigmoid(Xb @ w)
            g = Xb.T @ (p - y) + self.l2 * w
            Hm = (Xb.T * (p * (1 - p))) @ Xb + self.l2 * np.eye(len(w))
            w = w - np.linalg.solve(Hm, g)
        self.w = w
        return self

    def proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(np.c_[X, np.ones(len(X))] @ self.w)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(((self.proba(X) > 0.5) == (y > 0.5)).mean())


def make_toy_data(rng: np.random.Generator, n: int, dim: int = 6):
    """Two classes whose means differ along a few directions, with noise dimensions and heavy overlap.
    Most points are easy, a minority sit near the boundary and carry the information."""
    y = (rng.random(n) < 0.5).astype(float)
    X = rng.normal(0, 1.0, (n, dim))
    X[:, 0] += (2 * y - 1) * 1.1
    X[:, 1] += (2 * y - 1) * 0.6
    return X, y


def run_toy_learning_curve(strategy: str, seed: int, n_pool: int = 1500, n_test: int = 2000, init: int = 10, batch: int = 10, rounds: int = 12) -> Dict[str, list]:
    rng = np.random.default_rng(seed)
    Xp, yp = make_toy_data(rng, n_pool)
    Xt, yt = make_toy_data(rng, n_test)
    labeled = list(rng.choice(n_pool, init, replace=False))
    counts, accs = [], []
    for r in range(rounds + 1):
        model = LogReg().fit(Xp[labeled], yp[labeled])
        counts.append(len(labeled))
        accs.append(model.accuracy(Xt, yt))
        if r == rounds:
            break
        mask = np.ones(n_pool, bool)
        mask[labeled] = False
        pool_idx = np.nonzero(mask)[0]
        p = model.proba(Xp[pool_idx])
        unc = binary_entropy(p)
        picked = select_batch(strategy, batch, len(pool_idx), rng, uncertainty=unc, features=Xp[pool_idx], labeled_features=Xp[labeled])
        labeled.extend(pool_idx[picked].tolist())
    return {"n_labeled": counts, "accuracy": accs}


def toy_experiment(strategies: Sequence[str] = STRATEGIES, seeds: Sequence[int] = tuple(range(20)), **kw) -> Dict[str, Dict[str, list]]:
    """Mean learning curve per strategy over seeds, plus the area under the curve (mean accuracy over rounds).

    paired_vs_random is the per seed difference in area under the curve against the random baseline, with
    its standard error. A difference smaller than about two standard errors is not evidence of anything.
    """
    curves_by = {}
    n_labeled = None
    for s in strategies:
        runs = [run_toy_learning_curve(s, sd, **kw) for sd in seeds]
        curves_by[s] = np.array([r["accuracy"] for r in runs])
        n_labeled = runs[0]["n_labeled"]
    base = curves_by.get("random")
    out: Dict[str, Dict[str, list]] = {}
    for s in strategies:
        c = curves_by[s]
        entry = {"n_labeled": n_labeled, "mean_accuracy": c.mean(0).tolist(), "std_accuracy": c.std(0).tolist(),
                 "area_under_curve": float(c.mean()), "seeds": len(seeds)}
        if base is not None and s != "random" and len(seeds) > 1:
            d = c.mean(1) - base.mean(1)
            entry["paired_vs_random"] = {"mean_diff": float(d.mean()), "std_error": float(d.std(ddof=1) / np.sqrt(len(d)))}
        out[s] = entry
    return out


# ----------------------------------------------------------------------------- pool experiment with injected model
def run_pool_experiment(strategy: str, n_pool: int, features: np.ndarray, train_and_eval: Callable[[Sequence[int]], float],
                        score_pool: Callable[[Sequence[int]], np.ndarray], init: int = 200, batch: int = 200, rounds: int = 4, seed: int = 0) -> Dict[str, list]:
    """The loop that scripts/active_learning_experiment.py runs with a real detector, with the model injected.

    train_and_eval(labeled_indices) trains a model on those pool images and returns validation mAP50.
    score_pool(unlabeled_indices) returns one uncertainty value per image from the current model.
    The bookkeeping (disjoint sets, fixed budget, same initial set for every strategy at a given seed) is
    tested here with stub functions. The real model wiring is not run in this repository.
    """
    rng = np.random.default_rng(seed)
    labeled = [int(i) for i in np.random.default_rng(seed).choice(n_pool, init, replace=False)]  # same start for all strategies
    counts, scores = [], []
    for r in range(rounds + 1):
        counts.append(len(labeled))
        scores.append(float(train_and_eval(list(labeled))))
        if r == rounds:
            break
        mask = np.ones(n_pool, bool)
        mask[labeled] = False
        pool_idx = np.nonzero(mask)[0]
        unc = np.asarray(score_pool(pool_idx.tolist())) if strategy in ("uncertainty", "hybrid") else None
        picked = select_batch(strategy, batch, len(pool_idx), rng, uncertainty=unc, features=features[pool_idx], labeled_features=features[labeled])
        labeled.extend(pool_idx[picked].tolist())
    return {"strategy": strategy, "seed": seed, "n_labeled": counts, "map50": scores}
