"""Command builders and output parsers for trtexec (TensorRT).

trtexec ships with TensorRT. On Jetson with JetPack it is usually at /usr/src/tensorrt/bin/trtexec.
Flag names follow TensorRT 8.5 and newer (memPoolSize). Output wording changes slightly between
versions, so the parsers are tolerant and return what they can find.
Engines are specific to a GPU model and TensorRT version: build on the device you benchmark.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence

PRECISIONS = ("fp32", "fp16", "int8")


def find_trtexec() -> Optional[str]:
    p = shutil.which("trtexec")
    if p:
        return p
    for cand in ("/usr/src/tensorrt/bin/trtexec", "/usr/local/TensorRT/bin/trtexec"):
        if os.path.exists(cand):
            return cand
    return None


def build_command(
    onnx: str, engine: str, precision: str, workspace_mb: int = 4096,
    calib_cache: Optional[str] = None, extra: Sequence[str] = (), exe: str = "trtexec",
) -> List[str]:
    """Build an engine. For a QDQ quantized ONNX use precision int8 without a cache, because the
    scales are already in the graph. For an unquantized ONNX, int8 needs a calibration cache,
    otherwise TensorRT uses dummy scales and the speed is real but the accuracy is meaningless."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    cmd = [exe, f"--onnx={onnx}", f"--saveEngine={engine}", f"--memPoolSize=workspace:{workspace_mb}"]
    if precision == "fp16":
        cmd.append("--fp16")
    elif precision == "int8":
        cmd += ["--int8", "--fp16"]  # allow FP16 for layers that cannot run in INT8
        if calib_cache:
            cmd.append(f"--calib={calib_cache}")
    cmd += list(extra)
    return cmd


def bench_command(
    engine: str, iterations: int = 500, warmup_ms: int = 500, duration_s: int = 10,
    include_transfers: bool = True, profile_json: Optional[str] = None, exe: str = "trtexec",
) -> List[str]:
    cmd = [exe, f"--loadEngine={engine}", f"--warmUp={warmup_ms}", f"--iterations={iterations}", f"--duration={duration_s}"]
    if not include_transfers:
        cmd.append("--noDataTransfers")
    if profile_json:
        cmd += ["--dumpProfile", "--separateProfileRun", f"--exportProfile={profile_json}"]
    return cmd


_PAIR = re.compile(r"([A-Za-z]+(?:\(\d+%\))?) = ([\d.]+) ms")


def _line_values(text: str, label: str) -> Dict[str, float]:
    for line in text.splitlines():
        if f"{label}:" in line:
            return {k: float(v) for k, v in _PAIR.findall(line)}
    return {}


def parse_trtexec_output(text: str) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for key, label in (("latency", "Latency"), ("gpu_compute", "GPU Compute Time"), ("enqueue", "Enqueue Time"),
                       ("h2d", "H2D Latency"), ("d2h", "D2H Latency")):
        vals = _line_values(text, label)
        if vals:
            out[key] = vals
    m = re.search(r"Throughput: ([\d.]+) qps", text)
    if m:
        out["throughput_qps"] = float(m.group(1))
    return out


def parse_profile_json(path: str, top: int = 10) -> Dict[str, object]:
    """Read the per layer profile written by trtexec and return the slowest layers."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    layers = [d for d in data if isinstance(d, dict) and "name" in d and ("averageMs" in d or "timeMs" in d)]
    for d in layers:
        d["_ms"] = float(d.get("averageMs", d.get("timeMs", 0.0)))
    total = sum(d["_ms"] for d in layers) or 1.0
    layers.sort(key=lambda d: -d["_ms"])
    return {
        "total_layer_ms": total,
        "n_layers": len(layers),
        "top": [{"name": d["name"], "ms": d["_ms"], "percent": 100.0 * d["_ms"] / total} for d in layers[:top]],
    }


def run(cmd: Sequence[str], log_path: Optional[str] = None, timeout: Optional[float] = None) -> str:
    res = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)
    text = res.stdout + res.stderr
    if log_path:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(text)
    if res.returncode != 0:
        raise RuntimeError(f"trtexec failed with code {res.returncode}. Last lines:\n" + "\n".join(text.splitlines()[-15:]))
    return text
