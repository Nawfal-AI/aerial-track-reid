"""Vision language models for hazard analysis: prompts, output parsing, benchmark, event cascade.

A VLM can answer "is this scene a problem, and why?" in words, which a detector cannot. It is also slow
(seconds, not milliseconds), expensive and prone to inventing things. Three design rules follow:

  1. Ask for structured JSON, then parse defensively. Models wrap JSON in prose, add trailing commas or
     truncate. parse_response repairs what it can and reports what it could not.
  2. Measure, never trust. The benchmark reports accuracy, precision, recall, F1, category accuracy,
     false alarm (hallucination) rate, parse failure rate and latency, per prompt variant.
  3. Do not call the model on every frame. EventCascade calls it only when the tracker and rules (events.py)
     report something, and the call count is compared with periodic calling.

Back ends:
  MockVLM        deterministic stand in used by the tests. It reads hints from the case metadata, not pixels.
                 Its numbers describe the plumbing, never a real model.
  HFBackend      Hugging Face transformers model (Qwen2.5-VL, SmolVLM and similar). NOT RUN in this
                 repository: it needs weights, ideally a GPU, and a prompt format check per model.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

CATEGORIES = ("none", "person_in_restricted_zone", "loitering", "vehicle_stationary", "fire_or_smoke", "other")
SCHEMA_TEXT = (
    '{"hazard": true or false, "category": one of ' + ", ".join(f'"{c}"' for c in CATEGORIES) +
    ', "severity": integer 0 to 3, "reason": "one short sentence about what is visible"}'
)

PROMPTS: Dict[str, str] = {
    # no format instructions: the baseline that shows why structure matters
    "plain": "Look at this aerial security camera image. Is there anything hazardous or suspicious happening?",
    # explicit schema
    "json": "You are a security assistant for a drone that guards a private property. Look at the image and answer ONLY with JSON in this exact schema: "
            + SCHEMA_TEXT + ". If nothing is wrong use hazard false and category none.",
    # schema plus context from the tracker, which narrows the question and reduces invention
    "json_context": "You are a security assistant for a drone that guards a private property. The tracker reports: {event}. Check whether the image supports this. "
                    "Answer ONLY with JSON in this exact schema: " + SCHEMA_TEXT + ". Describe only what is visible. If you cannot tell, use hazard false and category none.",
    # two worked text examples
    "json_fewshot": "Answer ONLY with JSON in this schema: " + SCHEMA_TEXT + ".\n"
                    'Example 1: a person standing inside the marked zone near a door -> {"hazard": true, "category": "person_in_restricted_zone", "severity": 2, "reason": "A person stands in the restricted zone."}\n'
                    'Example 2: an empty garden with a parked car on the road -> {"hazard": false, "category": "none", "severity": 0, "reason": "No people in the zone."}\n'
                    "Tracker report: {event}. Now analyse the image.",
}


def build_prompt(variant: str, event: str = "none") -> str:
    if variant not in PROMPTS:
        raise ValueError(f"unknown prompt variant {variant}")
    return PROMPTS[variant].replace("{event}", event)


# ----------------------------------------------------------------------------- parsing
@dataclass
class Parsed:
    ok: bool
    repaired: bool = False
    hazard: Optional[bool] = None
    category: str = "none"
    severity: int = 0
    reason: str = ""
    raw: str = ""


def _extract_json_block(text: str) -> Optional[str]:
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    start = t.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return t[start : i + 1]
    return t[start:]  # unterminated: let the repair step close it


def _repair(s: str) -> str:
    s = re.sub(r",\s*([}\]])", r"\1", s)                       # trailing commas
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    if s.count('"') == 0 and "'" in s:
        s = s.replace("'", '"')
    if s.count('"') % 2 == 1:                                   # truncated string
        s += '"'
    s += "}" * max(s.count("{") - s.count("}"), 0)
    return s


def parse_response(text: str) -> Parsed:
    """JSON from a model reply. Falls back to cheap keyword rules for free text answers, flagged ok=False
    so a benchmark can count them as format failures while still using the verdict."""
    block = _extract_json_block(text or "")
    if block is not None:
        cut = block[: block.rfind(",")] if "," in block else block   # drop a half written last field
        for cand, rep in ((block, False), (_repair(block), True), (_repair(cut), True)):
            try:
                d = json.loads(cand)
            except json.JSONDecodeError:
                continue
            if not isinstance(d, dict) or "hazard" not in d:
                continue
            hz = d["hazard"]
            if isinstance(hz, str):
                hz = hz.strip().lower() in ("true", "yes", "1")
            cat = str(d.get("category", "none")).strip().lower().replace(" ", "_")
            if cat not in CATEGORIES:
                cat = "other" if hz else "none"
            try:
                sev = int(d.get("severity", 0))
            except (TypeError, ValueError):
                sev = 0
            return Parsed(True, rep, bool(hz), cat if hz else "none", max(0, min(3, sev)), str(d.get("reason", "")), text)
    low = (text or "").lower()
    neg = re.search(r"\b(no|not|nothing|none)\b[^.]{0,40}\b(hazard|suspicious|unusual|wrong|concern)", low)
    pos = re.search(r"\b(hazard|suspicious|intruder|trespass|danger|fire|smoke)\b", low)
    return Parsed(False, False, bool(pos) and not neg, "other" if (pos and not neg) else "none", 0, (text or "")[:200], text or "")


# ----------------------------------------------------------------------------- back ends
@dataclass
class Case:
    """One benchmark item. image may be None for the mock; label fields are the ground truth."""
    id: str
    hazard: bool
    category: str
    image: Optional[np.ndarray] = None
    event: str = "none"
    objects_present: Sequence[str] = ()


class MockVLM:
    """Deterministic stand in. skill is the probability of a correct verdict; fp_rate the chance of claiming a
    hazard on a safe scene; style controls the reply format so the parser can be exercised."""

    def __init__(self, skill: float = 0.9, fp_rate: float = 0.05, style: str = "json", seed: int = 0, latency_s: float = 0.0):
        self.skill, self.fp_rate, self.style, self.rng, self.latency_s = skill, fp_rate, style, np.random.default_rng(seed), latency_s
        self.calls = 0

    def generate(self, case: Case, prompt: str) -> str:
        self.calls += 1
        if self.latency_s:
            time.sleep(self.latency_s)
        if case.hazard:
            correct = self.rng.random() < self.skill
            hz, cat = (True, case.category) if correct else (False, "none")
        else:
            hz = self.rng.random() < self.fp_rate
            cat = "person_in_restricted_zone" if hz else "none"
        reason = "A person is visible in the zone." if hz else "Nothing unusual."
        d = {"hazard": hz, "category": cat, "severity": 2 if hz else 0, "reason": reason}
        if self.style == "json":
            return json.dumps(d)
        if self.style == "fenced_trailing_comma":
            return "Here is my answer:\n```json\n" + json.dumps(d)[:-1] + ",}\n```"
        if self.style == "truncated":
            return json.dumps(d)[:-8]
        if self.style == "prose":
            return ("I can see something hazardous and suspicious." if hz else "There is nothing suspicious here.")
        raise ValueError(self.style)


class HFBackend:  # pragma: no cover
    """Hugging Face image text model. NOT RUN in this repository.

    Written against the transformers chat template API (AutoProcessor, apply_chat_template). Model specific
    details differ, for example Qwen2.5-VL expects the qwen-vl-utils helpers for video, so check the model
    card. Use a small model first: HuggingFaceTB/SmolVLM-Instruct or Qwen/Qwen2.5-VL-3B-Instruct.
    """

    def __init__(self, model_id: str = "HuggingFaceTB/SmolVLM-Instruct", device: str = "cuda", max_new_tokens: int = 160, dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForVision2Seq.from_pretrained(model_id, torch_dtype=getattr(torch, dtype)).to(device)
        self.device, self.max_new_tokens = device, max_new_tokens
        self.calls = 0

    def generate(self, case: Case, prompt: str) -> str:
        from PIL import Image

        self.calls += 1
        img = Image.fromarray(case.image[:, :, ::-1])  # BGR to RGB
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = self.processor(text=text, images=[img], return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


# ----------------------------------------------------------------------------- benchmark
def _prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def benchmark(backend, cases: Sequence[Case], variant: str = "json_context") -> Dict[str, float]:
    """Run one prompt variant over all cases. A reply that cannot be parsed as JSON counts as a format
    failure, and its keyword verdict is still scored so that the failure is not hidden as silence."""
    tp = fp = fn = tn = 0
    cat_ok = cat_n = fmt_fail = repaired = 0
    lat: List[float] = []
    for c in cases:
        t0 = time.perf_counter()
        reply = backend.generate(c, build_prompt(variant, c.event))
        lat.append(time.perf_counter() - t0)
        p = parse_response(reply)
        fmt_fail += (not p.ok)
        repaired += int(p.ok and p.repaired)
        pred = bool(p.hazard)
        if c.hazard and pred:
            tp += 1
        elif c.hazard:
            fn += 1
        elif pred:
            fp += 1
        else:
            tn += 1
        if c.hazard and pred:
            cat_n += 1
            cat_ok += int(p.category == c.category)
    n = max(len(cases), 1)
    pr, rc, f1 = _prf(tp, fp, fn)
    neg = fp + tn
    return {"variant": variant, "n": len(cases), "accuracy": (tp + tn) / n, "precision": pr, "recall": rc, "f1": f1,
            "category_accuracy": cat_ok / cat_n if cat_n else 0.0,
            "false_alarm_rate": fp / neg if neg else 0.0,          # hazards invented on safe scenes
            "format_failure_rate": fmt_fail / n, "repaired_rate": repaired / n,
            "latency_mean_s": float(np.mean(lat)) if lat else 0.0, "latency_p95_s": float(np.percentile(lat, 95)) if lat else 0.0}


def benchmark_all(backend_factory: Callable[[], object], cases: Sequence[Case], variants: Sequence[str] = tuple(PROMPTS)) -> List[Dict[str, float]]:
    return [benchmark(backend_factory(), cases, v) for v in variants]


def make_synthetic_cases(n: int = 60, hazard_frac: float = 0.4, seed: int = 0) -> List[Case]:
    """Metadata only cases for the mock. Real cases are loaded with load_cases from a jsonl file."""
    rng = np.random.default_rng(seed)
    cats = [c for c in CATEGORIES if c not in ("none", "other")]
    out = []
    for i in range(n):
        hz = rng.random() < hazard_frac
        cat = str(rng.choice(cats)) if hz else "none"
        out.append(Case(f"syn{i}", bool(hz), cat, None, event=cat if hz else "none"))
    return out


def load_cases(jsonl_path: str, image_dir: str) -> List[Case]:
    """Each line: {"image": "name.jpg", "hazard": true, "category": "loitering", "event": "loitering"}."""
    import os

    import cv2

    cases = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            img = cv2.imread(os.path.join(image_dir, d["image"]))
            if img is None:
                raise FileNotFoundError(d["image"])
            cases.append(Case(d.get("id", str(i)), bool(d["hazard"]), d.get("category", "none"), img, d.get("event", "none")))
    return cases


# ----------------------------------------------------------------------------- cascade
@dataclass
class CascadeResult:
    frame: int
    event: str
    parsed: Parsed


class EventCascade:
    """Calls the VLM only when the event engine reports something, at most once per identity and kind within
    cooldown_frames. The tracker is the cheap always on stage and the VLM is the rare, expensive stage."""

    def __init__(self, backend, variant: str = "json_context", cooldown_frames: int = 150, kinds: Sequence[str] = ("zone_entry", "loitering", "vehicle_stationary")):
        self.backend, self.variant, self.cooldown, self.kinds = backend, variant, cooldown_frames, set(kinds)
        self._last: Dict[tuple, int] = {}
        self.results: List[CascadeResult] = []
        self.calls = 0

    def on_events(self, frame_idx: int, frame: np.ndarray, events) -> List[CascadeResult]:
        out = []
        for ev in events:
            if ev.kind not in self.kinds:
                continue
            key = (ev.gid, ev.kind, ev.zone)
            if key in self._last and frame_idx - self._last[key] < self.cooldown:
                continue
            self._last[key] = frame_idx
            case = Case(f"{frame_idx}_{ev.gid}", False, "none", frame, event=f"{ev.kind} by identity {ev.gid}" + (f" in zone {ev.zone}" if ev.zone else ""))
            reply = self.backend.generate(case, build_prompt(self.variant, case.event))
            self.calls += 1
            r = CascadeResult(frame_idx, ev.kind, parse_response(reply))
            self.results.append(r)
            out.append(r)
        return out


def periodic_call_count(n_frames: int, period_frames: int) -> int:
    return n_frames // max(period_frames, 1)


def cascade_cost_report(n_frames: int, fps: float, cascade_calls: int, periodic_period_s: float = 1.0, seconds_per_call: float = 2.0) -> Dict[str, float]:
    """Call counts and GPU seconds for event driven versus periodic calling. seconds_per_call is an input
    assumption to be replaced by a measured latency from benchmark()."""
    periodic = periodic_call_count(n_frames, int(round(periodic_period_s * fps)))
    return {"frames": n_frames, "cascade_calls": cascade_calls, "periodic_calls": periodic,
            "call_reduction_factor": (periodic / cascade_calls) if cascade_calls else float("inf"),
            "cascade_gpu_s": cascade_calls * seconds_per_call, "periodic_gpu_s": periodic * seconds_per_call,
            "assumed_seconds_per_call": seconds_per_call}
