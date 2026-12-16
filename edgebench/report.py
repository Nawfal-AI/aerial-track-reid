"""Write benchmark results as JSON, CSV and a plain bullet list."""
from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict


def write_report(result: Dict[str, Any], outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    hw = result["hardware"]
    cols = ["device_class", "variant", "active_provider", "fallback", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "fps",
            "pre_ms", "infer_ms", "post_ms", "AP50", "agree_f1", "power_w", "mj_per_inf"]
    with open(os.path.join(outdir, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for v in result["variants"]:
            t, acc, ag, pw = v["latency_total_ms"], v.get("accuracy", {}), v.get("agreement_vs_reference", {}), v.get("power", {})
            w.writerow([hw["device_class"], v["name"], v["providers_active"][0], v["provider_fallback"],
                        round(t["mean"], 3), round(t["p50"], 3), round(t["p95"], 3), round(t["p99"], 3),
                        round(v["fps_single_stream"], 2), round(v["latency_preprocess_ms"]["mean"], 3),
                        round(v["latency_infer_ms"]["mean"], 3), round(v["latency_postprocess_ms"]["mean"], 3),
                        round(acc.get("AP50", float("nan")), 4), round(ag.get("agree_f1", float("nan")), 4),
                        round(pw.get("mean_w", float("nan")), 2), round(pw.get("mj_per_inference", float("nan")), 1)])
    lines = ["Edge benchmark results", ""]
    lines.append(f"Device class: {hw['device_class']}; CPU: {hw['cpu']}; GPUs: {', '.join(hw['gpus']) or 'none'}")
    lines.append(f"ONNX Runtime {hw.get('onnxruntime')}, TensorRT python {hw.get('tensorrt_python')}")
    if result.get("warning"):
        lines += ["", "WARNING: " + result["warning"]]
    lines.append("")
    for v in result["variants"]:
        t = v["latency_total_ms"]
        s = (f"- {v['name']}: provider {v['providers_active'][0]}; total {t['mean']:.2f} ms mean, p50 {t['p50']:.2f}, "
             f"p95 {t['p95']:.2f}, p99 {t['p99']:.2f}; {v['fps_single_stream']:.1f} FPS single stream; "
             f"pre {v['latency_preprocess_ms']['mean']:.2f}, infer {v['latency_infer_ms']['mean']:.2f}, "
             f"post {v['latency_postprocess_ms']['mean']:.2f} ms")
        if "fps_pipelined" in v:
            s += f"; pipelined {v['fps_pipelined']:.1f} FPS"
        if "accuracy" in v:
            s += f"; AP50 {v['accuracy']['AP50']:.4f}"
        if "agreement_vs_reference" in v:
            s += f"; agreement F1 vs first variant {v['agreement_vs_reference']['agree_f1']:.4f}"
        p = v.get("power", {})
        if p.get("available"):
            s += f"; power {p['mean_w']:.1f} W mean ({p['backend']})"
            if "mj_per_inference" in p:
                s += f", {p['mj_per_inference']:.0f} mJ per inference"
        if v["provider_fallback"]:
            s += f"; FALLBACK: requested {v['providers_requested']}, active {v['providers_active']}"
        lines.append(s)
    with open(os.path.join(outdir, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
