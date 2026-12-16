"""ONNX Runtime benchmark over several variants (providers, precisions, model files).

Every variant records which execution providers were requested and which are actually active.
If a requested provider (for example TensorRT) is missing, the variant is flagged
provider_fallback so a CPU number can never pass as a GPU number.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aerialtrack.detector import decode_yolov8

from .accuracy import agreement, ap50, load_yolo_labels
from .hardware import collect_hardware_info, device_warning
from .pipeline import run_pipelined, run_sequential
from .power import PowerMonitor
from .preprocess import preprocess
from .quantize import list_images
from .stats import fps_from_ms, latency_stats


def build_providers(requested: Sequence[Any], available: Sequence[str]) -> Tuple[List[Any], List[str], List[str]]:
    """Returns (providers to pass to ORT, requested names, names dropped because unavailable)."""
    use, names, dropped = [], [], []
    for r in requested:
        name, opts = (r, None) if isinstance(r, str) else next(iter(r.items()))
        names.append(name)
        if name not in available:
            dropped.append(name)
            continue
        use.append(name if not opts else (name, dict(opts)))
    if not use:
        use = ["CPUExecutionProvider"]
    return use, names, dropped


def _load_frames(images: Sequence[str], limit: int) -> List[np.ndarray]:
    import cv2

    frames = []
    for p in images[:limit]:
        img = cv2.imread(p)
        if img is not None:
            frames.append(img)
    if not frames:
        raise ValueError("No readable images found")
    return frames


def run_variant(variant: Dict[str, Any], cfg: Dict[str, Any], frames: List[np.ndarray], image_paths: List[str],
                labels_dir: Optional[str], ref_preds: Optional[List[np.ndarray]]) -> Dict[str, Any]:
    import onnxruntime as ort

    model = variant.get("model", cfg["model"])
    use, requested, dropped = build_providers(variant.get("providers", ["CPUExecutionProvider"]), ort.get_available_providers())
    so = ort.SessionOptions()
    if cfg.get("intra_op_threads"):
        so.intra_op_num_threads = int(cfg["intra_op_threads"])
    t_load = time.perf_counter()
    sess = ort.InferenceSession(model, sess_options=so, providers=use)
    load_s = time.perf_counter() - t_load
    inp = sess.get_inputs()[0]
    size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else int(cfg.get("imgsz", 640))
    half = "float16" in inp.type
    conf, iou = float(cfg.get("conf", 0.1)), float(cfg.get("iou", 0.6))

    def pre(frame):
        blob, ratio, pad = preprocess(frame, size)
        return (blob.astype(np.float16) if half else blob), ratio, pad, frame.shape[:2]

    def infer(x):
        blob, ratio, pad, shape = x
        return sess.run(None, {inp.name: blob})[0].astype(np.float32), ratio, pad, shape

    def post(x):
        out, ratio, pad, shape = x
        return decode_yolov8(out, ratio, pad, conf, iou, shape)

    n = len(frames)
    for i in range(int(cfg.get("warmup", 10))):
        post(infer(pre(frames[i % n])))

    t_pre, t_inf, t_post, t_tot = [], [], [], []
    runs = int(cfg.get("runs", 100))
    mon = PowerMonitor(cfg.get("power", "none"))
    with mon:
        for i in range(runs):
            f = frames[i % n]
            a = time.perf_counter()
            x = pre(f)
            b = time.perf_counter()
            y = infer(x)
            c = time.perf_counter()
            post(y)
            d = time.perf_counter()
            t_pre.append((b - a) * 1e3)
            t_inf.append((c - b) * 1e3)
            t_post.append((d - c) * 1e3)
            t_tot.append((d - a) * 1e3)
    total = latency_stats(t_tot)
    res: Dict[str, Any] = {
        "name": variant["name"], "model": model, "size": size,
        "providers_requested": requested, "providers_active": sess.get_providers(),
        "providers_dropped_unavailable": dropped,
        "provider_fallback": bool(dropped) or sess.get_providers()[0] != requested[0],
        "session_load_s": load_s,
        "latency_total_ms": total, "latency_preprocess_ms": latency_stats(t_pre),
        "latency_infer_ms": latency_stats(t_inf), "latency_postprocess_ms": latency_stats(t_post),
        "fps_single_stream": fps_from_ms(total["mean"]),
        "power": mon.summary(runs),
    }

    pf = int(cfg.get("pipelined_frames", 0))
    if pf:
        items = [frames[i % n] for i in range(pf)]
        _, seq_t = run_sequential(items, pre, infer, post)
        _, pipe_t = run_pipelined(items, pre, infer, post)
        res["fps_sequential_check"] = pf / seq_t
        res["fps_pipelined"] = pf / pipe_t

    na = min(int(cfg.get("accuracy_images", 0)), len(image_paths))
    preds: List[np.ndarray] = []
    if na:
        import cv2

        gts = []
        for p in image_paths[:na]:
            img = cv2.imread(p)
            preds.append(post(infer(pre(img))))
            if labels_dir:
                lp = os.path.join(labels_dir, os.path.splitext(os.path.basename(p))[0] + ".txt")
                gts.append(load_yolo_labels(lp, img.shape[1], img.shape[0]))
        if labels_dir:
            res["accuracy"] = ap50(preds, gts)
        if ref_preds is not None:
            res["agreement_vs_reference"] = agreement(ref_preds[:na], preds)
    res["_preds"] = preds
    return res


def run_benchmark(cfg: Dict[str, Any]) -> Dict[str, Any]:
    images = list_images(cfg["images"])
    frames = _load_frames(images, int(cfg.get("cache_images", 50)))
    hw = collect_hardware_info()
    results, ref = [], None
    for v in cfg["variants"]:
        r = run_variant(v, cfg, frames, images, cfg.get("labels"), ref)
        if ref is None and r["_preds"]:
            ref = r["_preds"]
        r.pop("_preds")
        results.append(r)
    return {"hardware": hw, "warning": device_warning(hw), "config": {k: v for k, v in cfg.items() if k != "variants"}, "variants": results}
