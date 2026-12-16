"""Qualcomm AI Hub helpers: list hosted devices, compile and profile a model on one.

Requires: pip install qai-hub, then configure your API token as described in the AI Hub documentation.
Qualcomm Dragonwing boards (for example IQ-9075 EVK, RB3 Gen 2 Vision Kit) have appeared in
AI Hub profile jobs; availability and device names change, so always list them first.
This module was written from the public qai_hub Python API and has not been run in the sandbox
where this repository was generated (no account). Results are the service's estimates from a
hosted device, not measurements on your own board.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional


def list_devices() -> list:
    import qai_hub as hub

    return [d.name for d in hub.get_devices()]


def profile(onnx_path: str, device_name: str, size: int = 640, input_name: str = "images", options: str = "") -> Dict[str, Any]:
    import qai_hub as hub

    device = hub.Device(device_name)
    compile_job = hub.submit_compile_job(
        model=onnx_path, device=device, input_specs={input_name: ((1, 3, size, size), "float32")}, options=options,
    )
    compile_job.wait()
    profile_job = hub.submit_profile_job(model=compile_job.get_target_model(), device=device)
    profile_job.wait()
    data = profile_job.download_profile()
    summary = (data or {}).get("execution_summary", {})
    return {
        "device": device_name, "job_url": getattr(profile_job, "url", None),
        "estimated_inference_time_us": summary.get("estimated_inference_time"),
        "estimated_peak_memory_bytes": summary.get("estimated_inference_peak_memory"),
        "raw_keys": sorted((data or {}).keys()),
    }


def save(result: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
