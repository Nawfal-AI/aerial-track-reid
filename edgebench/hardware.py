"""Collect facts about the machine so that every result carries its own provenance.

device_class is one of: jetson, desktop_gpu, cpu. Reports print a visible warning when the
class is not jetson, so numbers from a desktop GPU can never be mistaken for Jetson numbers.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Any, Dict, List, Optional


def _run(cmd: List[str], timeout: float = 5.0) -> Optional[str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _read(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "ignore").strip("\x00\n ")
    except OSError:
        return None


def _cpu_model() -> str:
    txt = _read("/proc/cpuinfo")
    if txt:
        for line in txt.splitlines():
            if line.lower().startswith(("model name", "hardware", "processor")) and ":" in line:
                val = line.split(":", 1)[1].strip()
                if val and not val.isdigit():
                    return val
    return platform.processor() or platform.machine()


def collect_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import onnxruntime as ort

        info["onnxruntime"] = ort.__version__
        info["ort_providers_available"] = ort.get_available_providers()
    except ImportError:
        info["onnxruntime"] = None
    try:
        import cv2

        info["opencv"] = cv2.__version__
    except ImportError:
        info["opencv"] = None
    try:
        import tensorrt  # type: ignore

        info["tensorrt_python"] = tensorrt.__version__
    except ImportError:
        info["tensorrt_python"] = None

    tegra = _read("/etc/nv_tegra_release")
    gpus: List[str] = []
    if shutil.which("nvidia-smi"):
        out = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
        if out:
            gpus = [l.strip() for l in out.splitlines() if l.strip()]
    info["gpus"] = gpus
    if tegra:
        info["device_class"] = "jetson"
        info["jetson_release"] = tegra.splitlines()[0] if tegra else None
        info["jetson_model"] = _read("/proc/device-tree/model")
        if shutil.which("nvpmodel"):
            info["nvpmodel"] = _run(["nvpmodel", "-q"])
    elif gpus:
        info["device_class"] = "desktop_gpu"
    else:
        info["device_class"] = "cpu"
    return info


def device_warning(info: Dict[str, Any]) -> Optional[str]:
    if info.get("device_class") == "jetson":
        return None
    return (
        f"These numbers were measured on device class '{info.get('device_class')}', NOT on a Jetson. "
        "Do not present them as Jetson results."
    )
