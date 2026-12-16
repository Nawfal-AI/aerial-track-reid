"""The retraining decision logic: when to retrain, and whether a retrained model may replace the old one.

Two small, testable pieces and a simulation that joins them with the drift monitor.

  RetrainTrigger   turns a drift report into a decision, with a cooldown and a minimum number of newly
                   labeled images, so that a noisy alarm does not cause a training run every hour
  PromotionGate    a candidate model replaces the production model only if it is better on the validation
                   set that includes the new conditions, does not get worse on any class by more than a
                   tolerance, and fits the latency budget of the target device

Everything that touches training, GPUs or labeling tools stays outside this file. The loop is
  monitor -> trigger -> select images (active.py) -> label (labelio.py) -> train -> gate -> shadow run ->
  promote or roll back
and only the decisions are implemented and tested here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# ----------------------------------------------------------------------------- trigger
@dataclass
class Decision:
    action: str                 # none, collect, retrain
    reasons: List[str] = field(default_factory=list)


@dataclass
class RetrainTrigger:
    min_drifted_signals: int = 1
    min_new_labels: int = 200
    cooldown_frames: int = 50_000
    last_retrain_frame: Optional[int] = None

    def decide(self, frame: int, drifted_signals: Sequence[str], n_new_labels: int) -> Decision:
        if len(drifted_signals) < self.min_drifted_signals:
            return Decision("none", ["no drift"])
        if self.last_retrain_frame is not None and frame - self.last_retrain_frame < self.cooldown_frames:
            return Decision("none", [f"cooldown, {self.cooldown_frames - (frame - self.last_retrain_frame)} frames left"])
        if n_new_labels < self.min_new_labels:
            return Decision("collect", [f"drift in {', '.join(drifted_signals)}", f"only {n_new_labels} of {self.min_new_labels} labels available"])
        return Decision("retrain", [f"drift in {', '.join(drifted_signals)}", f"{n_new_labels} new labels"])

    def mark_retrained(self, frame: int) -> None:
        self.last_retrain_frame = frame


# ----------------------------------------------------------------------------- gate
@dataclass
class PromotionGate:
    min_map_gain: float = 0.005          # overall mAP50 must improve by at least this
    max_class_regression: float = 0.02   # no class may lose more than this in AP50
    max_latency_increase: float = 0.10   # fraction, on the target device
    min_val_images: int = 100

    def check(self, candidate: Dict, production: Dict) -> Tuple[bool, List[str]]:
        """Each dict: {"map50": float, "per_class": {name: ap50}, "latency_ms": float, "n_val": int}."""
        why: List[str] = []
        if candidate.get("n_val", 0) < self.min_val_images:
            why.append(f"validation set too small ({candidate.get('n_val', 0)} < {self.min_val_images})")
        gain = candidate["map50"] - production["map50"]
        if gain < self.min_map_gain:
            why.append(f"mAP50 gain {gain:+.4f} below {self.min_map_gain}")
        for cls, ap in production.get("per_class", {}).items():
            new = candidate.get("per_class", {}).get(cls)
            if new is None:
                why.append(f"class {cls} missing in candidate")
            elif ap - new > self.max_class_regression:
                why.append(f"class {cls} regressed by {ap - new:.4f}")
        if "latency_ms" in candidate and "latency_ms" in production:
            allowed = production["latency_ms"] * (1.0 + self.max_latency_increase)
            if candidate["latency_ms"] > allowed:
                why.append(f"latency {candidate['latency_ms']:.1f} ms above allowed {allowed:.1f} ms")
        return (len(why) == 0), why


# ----------------------------------------------------------------------------- simulation
def simulate_night_drift(n_frames: int = 800, drift_at: int = 400, seed: int = 0, window: int = 150, check_every: int = 25) -> Dict:
    """Synthetic stream: daylight frames, then the light drops to 15 percent at drift_at. Reports how many
    frames passed before the monitor raised an alert, and the number of false alarms before the drift.

    The scene is the synthetic occlusion scenario, so this checks the monitoring logic and its delay. It
    says nothing about real footage.
    """
    import numpy as np

    from .lowlight import darken
    from .monitor import DriftMonitor, StreamingMonitor, frame_stats
    from .sim import Scenario, SimConfig

    import cv2

    sc = Scenario(SimConfig(seed=seed, frames=n_frames))
    rng = np.random.default_rng(seed)

    def small(t: int) -> np.ndarray:   # a monitor works on downscaled frames, which is also 4 times cheaper
        return cv2.resize(sc.render(t), (320, 240), interpolation=cv2.INTER_AREA)

    ref_stats = [frame_stats(small(t)) for t in range(0, 150)]
    ref = {k: np.array([s[k] for s in ref_stats]) for k in ("brightness", "contrast", "sharpness")}
    sm = StreamingMonitor(DriftMonitor(ref), window=window, check_every=check_every)
    first_alert = None
    false_alarms = 0
    for t in range(150, n_frames):
        img = small(t)
        if t >= drift_at:
            img = darken(img, 0.15, rng=rng)
        alert = sm.add(frame_stats(img))
        if alert and t < drift_at:
            false_alarms += 1
        if alert and t >= drift_at and first_alert is None:
            first_alert = {"frame": t, "signals": alert["signals"]}
    trig = RetrainTrigger(min_new_labels=100, cooldown_frames=10**9)
    decision = trig.decide(first_alert["frame"], first_alert["signals"], 150) if first_alert else Decision("none", ["no alert"])
    return {"drift_at": drift_at, "first_alert": first_alert, "delay_frames": (first_alert["frame"] - drift_at) if first_alert else None,
            "false_alarms_before_drift": false_alarms, "decision": decision.action, "reasons": decision.reasons}
