"""Benchmark vision language models for hazard analysis over all prompt variants.

Usage:
    python scripts/vlm_benchmark.py mock                                    # offline check of the code, no model
    python scripts/vlm_benchmark.py hf MODEL_ID CASES_JSONL IMAGE_DIR [DEVICE]  # real model, GPU machine

CASES_JSONL has one JSON object per line:
    {"image": "a.jpg", "hazard": true, "category": "loitering", "event": "loitering"}
category is one of: none, person_in_restricted_zone, loitering, vehicle_stationary, fire_or_smoke, other.
Label at least 100 images yourself, about 40 percent hazards and 60 percent safe, with some hard negatives
(a person on the street next to the property, a delivery van, shadows). A benchmark made only of easy
cases says nothing.

Suggested models: HuggingFaceTB/SmolVLM-Instruct (small), Qwen/Qwen2.5-VL-3B-Instruct. The hf mode is NOT RUN
in this repository. Writes results/real/vlm_<model>.json (hf) or results/offline/vlm_mock_cli.json (mock).
Report the false alarm rate and the latency next to accuracy. A model that invents hazards is not usable.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aerialtrack.summary import envelope, save_result  # noqa: E402
from aerialtrack.vlm import MockVLM, PROMPTS, HFBackend, benchmark, load_cases, make_synthetic_cases  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("mock", "hf"):
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "mock":
        cases, factory, name, src, dev, folder = make_synthetic_cases(100), (lambda: MockVLM(seed=1)), "mock", "synthetic", "cpu", "results/offline"
    else:
        model_id, jsonl, imgdir = sys.argv[2:5]
        device = sys.argv[5] if len(sys.argv) > 5 else "cuda"
        cases = load_cases(jsonl, imgdir)
        backend = HFBackend(model_id, device)
        factory, name, src, dev, folder = (lambda: backend), model_id.replace("/", "_"), "real", "desktop_gpu", "results/real"
    rows = {}
    for v in PROMPTS:
        rows[v] = benchmark(factory(), cases, v)
        print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in rows[v].items()})
    print(save_result(envelope(f"vlm_benchmark_{name}", rows, data_source=src, device_class=dev, notes=f"{len(cases)} cases, one run per prompt variant, greedy decoding."), folder, f"vlm_{name}" if src == "real" else "vlm_mock_cli"))


if __name__ == "__main__":
    main()
