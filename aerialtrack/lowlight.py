"""Night and thermal handling.

Three separate things live here:

  1. A physically motivated night simulator (darken). It works in linear light, so halving the exposure
     really halves the photons, then adds signal dependent noise and encodes back to 8 bit. It lets
     robustness be measured on any daytime dataset before real night footage exists.
  2. Enhancement that can run per frame on a CPU: auto gamma to a target brightness and CLAHE on the
     lightness channel. They are cheap, but they cannot create information that the sensor never
     recorded, and they amplify noise. Report numbers with and without them.
  3. Thermal (infrared) helpers: percentile normalisation of raw radiometric frames to 8 bit and a crude
     visible to thermal converter for tests. Colour is absent in thermal, so a colour histogram
     appearance cue loses its meaning there. A learned re-ID embedder trained on infrared is needed.

Nothing in this module claims to match a real low light camera. Real night and thermal results come from
scripts/train_lowlight.py on LLVIP or HIT-UAV, which has not been run in this repository.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


# ----------------------------------------------------------------------------- measuring
def mean_brightness(img: np.ndarray) -> float:
    """Mean of the luminance in 0..255 (BGR input) or of the plane itself (gray input)."""
    if img.ndim == 2:
        return float(img.mean())
    b, g, r = img[..., 0].astype(np.float64), img[..., 1].astype(np.float64), img[..., 2].astype(np.float64)
    return float((0.114 * b + 0.587 * g + 0.299 * r).mean())


def is_low_light(img: np.ndarray, threshold: float = 60.0) -> bool:
    return mean_brightness(img) < threshold


# ----------------------------------------------------------------------------- simulating night
def darken(img: np.ndarray, gain: float, noise: float = 0.01, rng: Optional[np.random.Generator] = None, gamma: float = 2.2) -> np.ndarray:
    """Simulate a lower exposure. gain 1.0 keeps the image, 0.1 is ten times less light.

    noise is the read noise standard deviation in linear units (0..1) at gain 1; shot noise grows with the
    square root of the signal. The same noise strength is applied after the gain, as a sensor would.
    Lookup tables for the gamma curve and float32 keep it fast enough for video rates on a CPU.
    """
    rng = rng or np.random.default_rng(0)
    decode = ((np.arange(256, dtype=np.float32) / 255.0) ** gamma).astype(np.float32)
    lin = decode[img] * np.float32(gain)
    lin += rng.standard_normal(lin.shape, dtype=np.float32) * np.sqrt(np.maximum(lin, 0.0) * np.float32(0.002))
    lin += rng.standard_normal(lin.shape, dtype=np.float32) * np.float32(noise * 0.1)
    n = 4095
    encode = np.round(((np.arange(n + 1, dtype=np.float32) / n) ** (1.0 / gamma)) * 255.0).astype(np.uint8)
    idx = np.clip(lin * n + 0.5, 0, n).astype(np.int32)
    return encode[idx]


# ----------------------------------------------------------------------------- enhancing
def auto_gamma(img: np.ndarray, target: float = 110.0) -> np.ndarray:
    """Choose the gamma that moves the mean brightness to target, then apply it with a lookup table."""
    m = max(mean_brightness(img), 1.0) / 255.0
    t = min(max(target / 255.0, 0.05), 0.95)
    gamma = np.log(t) / np.log(m) if m < 0.999 else 1.0
    gamma = float(np.clip(gamma, 0.2, 1.5))
    lut = (np.linspace(0.0, 1.0, 256) ** gamma * 255.0).round().astype(np.uint8)
    return lut[img]


def clahe(img: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Contrast limited adaptive histogram equalisation on the L channel of LAB (or on a gray image)."""
    import cv2

    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    if img.ndim == 2:
        return c.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = c.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance(img: np.ndarray, method: str = "gamma_clahe", target: float = 110.0) -> np.ndarray:
    if method == "none":
        return img
    if method == "gamma":
        return auto_gamma(img, target)
    if method == "clahe":
        return clahe(img)
    if method == "gamma_clahe":
        return clahe(auto_gamma(img, target))
    raise ValueError(f"unknown enhancement method: {method}")


def adaptive_preprocess(threshold: float = 60.0, method: str = "gamma_clahe"):
    """Returns a callable for run_pipeline(preprocess=...): enhance only frames that are dark."""

    def f(frame: np.ndarray) -> np.ndarray:
        return enhance(frame, method) if is_low_light(frame, threshold) else frame

    return f


# ----------------------------------------------------------------------------- thermal
def normalize_thermal(arr: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0, invert: bool = False) -> np.ndarray:
    """Raw thermal frame (uint16 counts, float temperatures or uint8) to a 3 channel uint8 image.

    Percentile clipping keeps one hot pixel from flattening the contrast of the whole frame. invert=True
    flips white hot to black hot, because detectors trained on one polarity transfer poorly to the other.
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., 0]
    lo, hi = np.percentile(a, [low_pct, high_pct])
    if hi - lo < 1e-9:
        out = np.zeros_like(a)
    else:
        out = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    if invert:
        out = 1.0 - out
    g = np.round(out * 255.0).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def fake_thermal(img: np.ndarray, rng: Optional[np.random.Generator] = None, blur: int = 5, noise: float = 4.0) -> np.ndarray:
    """Crude visible to thermal conversion for tests: luminance only, blurred, noisy, low contrast.
    It is not a physical model."""
    import cv2

    rng = rng or np.random.default_rng(0)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g = cv2.GaussianBlur(g, (blur | 1, blur | 1), 0)
    g = 0.5 * g + 60.0 + rng.normal(0.0, noise, g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- robustness of the appearance cue
def appearance_robustness(scenario, embedder, gains: Sequence[float] = (1.0, 0.5, 0.25, 0.1, 0.05, 0.02),
                          methods: Sequence[str] = ("none", "gamma", "gamma_clahe"), probe_frames: Optional[Sequence[int]] = None,
                          seed: int = 0) -> List[Dict]:
    """Rank 1 identity matching of darkened crops against a clean gallery, per gain and per enhancement.

    The gallery holds one clean crop per identity, taken at the first frame where that identity is visible.
    The probes are crops of the same identities at later frames (only where the identity is visible),
    darkened and optionally enhanced. A probe is correct when its nearest gallery embedding (cosine) is the
    right identity. With a colour histogram embedder this measures how fast the colour cue falls apart as
    light disappears. It is a synthetic test of the cue, not of a detector.
    """
    rng = np.random.default_rng(seed)
    n = len(scenario.colors)
    T = len(scenario.track)
    if probe_frames is None:
        probe_frames = list(range(20, T, 20))

    gal = np.zeros((n, embedder.dim))
    for k in range(n):
        t0 = next(t for t in range(T) if scenario.visible[t][k])
        gal[k] = embedder.embed(scenario.render(t0), scenario.track[t0][k : k + 1])[0]

    clean = {t: scenario.render(t) for t in probe_frames if t < T}
    out = []
    for gain in gains:
        dark_frames = {t: darken(img, gain, rng=rng) for t, img in clean.items()}
        for method in methods:
            correct = total = 0
            for t, dark in dark_frames.items():
                enh = enhance(dark, method)
                q = embedder.embed(enh, scenario.track[t])
                pred = np.argmax(q @ gal.T, axis=1)
                vis = scenario.visible[t]
                correct += int(((pred == np.arange(n)) & vis).sum())
                total += int(vis.sum())
            bright = float(np.mean([mean_brightness(f) for f in dark_frames.values()]))
            out.append({"gain": float(gain), "enhancement": method, "rank1": correct / max(total, 1), "mean_brightness_dark": bright})
    return out
