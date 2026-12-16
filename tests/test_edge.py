import ctypes
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from edgebench import trt
from edgebench.accuracy import agreement, ap50, load_yolo_labels
from edgebench.bench import build_providers, run_benchmark
from edgebench.hardware import collect_hardware_info, device_warning
from edgebench.pipeline import run_pipelined, run_sequential
from edgebench.power import PowerMonitor, parse_tegrastats_line, total_from_rails
from edgebench.preprocess import preprocess
from edgebench.quantize import check_disjoint, list_images, quantize_int8
from edgebench.report import write_report
from edgebench.stats import latency_stats

from edge_helpers import make_tiny_detector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- C++ reference of the CUDA kernel
@pytest.fixture(scope="module")
def lb_lib(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")
    out = str(tmp_path_factory.mktemp("lb") / "liblb.so")
    src = os.path.join(ROOT, "cuda", "preprocess_cpu.cpp")
    subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", src, "-o", out], check=True)
    lib = ctypes.CDLL(out)
    lib.lb_cpu.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.lb_params.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return lib


@pytest.mark.parametrize("w,h,s", [(1920, 1080, 1280), (640, 480, 640), (1001, 757, 512), (320, 240, 640), (1080, 1920, 640)])
def test_cpp_letterbox_matches_opencv_pipeline(lb_lib, w, h, s):
    import cv2

    rng = np.random.default_rng(w + h)
    base = cv2.resize(rng.integers(0, 255, (12, 16, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.clip(base.astype(int) + rng.integers(-10, 10, (h, w, 3)), 0, 255).astype(np.uint8)
    ref, _, _ = preprocess(img, s)
    out = np.zeros((3, s, s), np.float32)
    lb_lib.lb_cpu(np.ascontiguousarray(img).ctypes.data, w, h, s, out.ctypes.data)
    assert np.abs(out - ref[0]).max() * 255 < 1.5  # OpenCV uses 11 bit fixed point arithmetic


def test_cpp_letterbox_padding_geometry_matches_python(lb_lib):
    from aerialtrack.detector import letterbox

    for w, h, s in [(1920, 1080, 1280), (777, 333, 640), (500, 900, 320)]:
        img = np.zeros((h, w, 3), np.uint8)
        _, ratio, (left, top) = letterbox(img, s)
        p = (ctypes.c_int * 4)()
        lb_lib.lb_params(w, h, s, p)
        assert (p[2], p[3]) == (int(left), int(top))


# ---------------------------------------------------------------- accuracy helpers
def test_ap50_perfect_and_degraded():
    gts = [np.array([[0, 10, 10, 50, 50], [1, 60, 60, 90, 90]], float)]
    perfect = [np.array([[10, 10, 50, 50, 0.9, 0], [60, 60, 90, 90, 0.8, 1]], float)]
    assert ap50(perfect, gts)["AP50"] == pytest.approx(1.0)
    wrong_box = [np.array([[200, 200, 240, 240, 0.9, 0], [60, 60, 90, 90, 0.8, 1]], float)]
    assert ap50(wrong_box, gts)["AP50"] == pytest.approx(0.5)
    assert ap50([np.zeros((0, 6))], gts)["AP50"] == 0.0


def test_agreement_with_itself_is_perfect():
    d = [np.array([[10, 10, 50, 50, 0.9, 0], [60, 60, 90, 90, 0.8, 1]], float)]
    assert agreement(d, d)["agree_f1"] == pytest.approx(1.0)
    assert agreement(d, [np.zeros((0, 6))])["agree_recall"] == 0.0


def test_yolo_label_loader(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("2 0.5 0.5 0.2 0.4\n")
    g = load_yolo_labels(str(p), 100, 200)
    assert np.allclose(g, [[2, 40, 60, 60, 140]])


# ---------------------------------------------------------------- TensorRT command and parsers
def test_trt_build_commands():
    c = trt.build_command("m.onnx", "e.plan", "fp16")
    assert "--fp16" in c and "--int8" not in c
    c = trt.build_command("m.onnx", "e.plan", "int8", calib_cache="c.cache")
    assert "--int8" in c and "--calib=c.cache" in c
    with pytest.raises(ValueError):
        trt.build_command("m.onnx", "e.plan", "int4")
    assert "--noDataTransfers" in trt.bench_command("e.plan", include_transfers=False)


SAMPLE = """[I] Throughput: 182.31 qps
[I] Latency: min = 5.31 ms, max = 7.02 ms, mean = 5.48 ms, median = 5.45 ms, percentile(90%) = 5.7 ms, percentile(95%) = 5.8 ms, percentile(99%) = 6.4 ms
[I] Enqueue Time: min = 0.9 ms, max = 1.4 ms, mean = 1.0 ms, median = 1.0 ms
[I] GPU Compute Time: min = 5.1 ms, max = 6.8 ms, mean = 5.3 ms, median = 5.28 ms, percentile(99%) = 6.2 ms
"""


def test_trtexec_output_parser():
    r = trt.parse_trtexec_output(SAMPLE)
    assert r["throughput_qps"] == pytest.approx(182.31)
    assert r["latency"]["mean"] == pytest.approx(5.48) and r["latency"]["percentile(99%)"] == pytest.approx(6.4)
    assert r["gpu_compute"]["median"] == pytest.approx(5.28)


def test_profile_json_parser(tmp_path):
    p = tmp_path / "prof.json"
    p.write_text(json.dumps([{"count": 100}, {"name": "conv_a", "averageMs": 3.0, "percentage": 60},
                             {"name": "conv_b", "averageMs": 1.5}, {"name": "resize", "averageMs": 0.5}]))
    r = trt.parse_profile_json(str(p), top=2)
    assert r["n_layers"] == 3 and r["top"][0]["name"] == "conv_a"
    assert r["top"][0]["percent"] == pytest.approx(60.0)


# ---------------------------------------------------------------- power
def test_tegrastats_parsing_and_total():
    line = "12-13-2026 10:00:00 RAM 3012/7620MB GR3D_FREQ 45% VDD_IN 6125mW/6000mW VDD_CPU_CV 1020mW/900mW"
    r = parse_tegrastats_line(line)
    assert r["VDD_IN"] == pytest.approx(6.125) and total_from_rails(r) == pytest.approx(6.125)
    assert total_from_rails({"A": 1.0, "B": 2.0}) == pytest.approx(3.0)
    assert total_from_rails({}) is None


def test_power_monitor_none_backend():
    with PowerMonitor("none") as m:
        pass
    assert m.summary()["available"] is False
    with pytest.raises(ValueError):
        PowerMonitor("watt-o-meter")


# ---------------------------------------------------------------- pipeline, stats, hardware
def test_pipelined_matches_sequential_results():
    import time

    def pre(x):
        time.sleep(0.003)
        return x + 1

    def infer(x):
        time.sleep(0.003)
        return x * 2

    def post(x):
        time.sleep(0.003)
        return x - 3

    items = list(range(20))
    a, ta = run_sequential(items, pre, infer, post)
    b, tb = run_pipelined(items, pre, infer, post)
    assert a == b == [(i + 1) * 2 - 3 for i in items]
    assert tb < ta  # stages overlap


def test_latency_stats_and_hardware():
    s = latency_stats(list(range(1, 101)))
    assert s["p50"] == pytest.approx(50.5) and s["max"] == 100 and s["n"] == 100
    hw = collect_hardware_info()
    assert hw["device_class"] in ("jetson", "desktop_gpu", "cpu")
    assert (device_warning(hw) is None) == (hw["device_class"] == "jetson")


def test_build_providers_drops_unavailable_and_records_it():
    use, names, dropped = build_providers(
        [{"TensorrtExecutionProvider": {"trt_fp16_enable": True}}, "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    )
    assert use == ["CPUExecutionProvider"] and dropped == ["TensorrtExecutionProvider"]
    assert names[0] == "TensorrtExecutionProvider"


# ---------------------------------------------------------------- quantization and the benchmark end to end
@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    import cv2

    d = tmp_path_factory.mktemp("edge")
    rng = np.random.default_rng(1)
    for sub, n in (("eval", 6), ("calib", 8)):
        os.makedirs(d / sub / "images")
        os.makedirs(d / sub / "labels")
        for i in range(n):
            cv2.imwrite(str(d / sub / "images" / f"{sub}_{i}.jpg"), rng.integers(0, 255, (60, 80, 3), dtype=np.uint8))
            (d / sub / "labels" / f"{sub}_{i}.txt").write_text("0 0.5 0.5 0.3 0.4\n1 0.2 0.3 0.1 0.2\n")
    make_tiny_detector(str(d / "tiny.onnx"), size=64)
    return d


def test_int8_qdq_quantization_runs(workspace):
    import onnxruntime as ort

    calib = list_images(str(workspace / "calib" / "images"))
    info = quantize_int8(str(workspace / "tiny.onnx"), str(workspace / "tiny_int8.onnx"), calib, 64, method="minmax")
    assert info["quantize_nodes"] > 0
    sess = ort.InferenceSession(str(workspace / "tiny_int8.onnx"), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"images": np.random.rand(1, 3, 64, 64).astype(np.float32)})[0]
    assert out.shape == (1, 8, 64)


def test_calibration_must_not_overlap_evaluation(workspace):
    ev = list_images(str(workspace / "eval" / "images"))
    with pytest.raises(ValueError):
        check_disjoint(ev[:2], ev)
    check_disjoint(list_images(str(workspace / "calib" / "images")), ev)


def test_benchmark_end_to_end_and_report(workspace, tmp_path):
    cfg = {
        "model": str(workspace / "tiny.onnx"), "images": str(workspace / "eval" / "images"),
        "labels": str(workspace / "eval" / "labels"), "imgsz": 64, "conf": 0.3, "iou": 0.6,
        "warmup": 2, "runs": 12, "accuracy_images": 6, "pipelined_frames": 12, "cache_images": 6, "power": "none",
        "variants": [
            {"name": "cpu_fp32", "providers": ["CPUExecutionProvider"]},
            {"name": "trt_fp16_requested", "providers": [{"TensorrtExecutionProvider": {"trt_fp16_enable": True}}, "CPUExecutionProvider"]},
        ],
    }
    res = run_benchmark(cfg)
    a, b = res["variants"]
    assert a["latency_total_ms"]["n"] == 12 and a["fps_single_stream"] > 0
    assert "AP50" in a["accuracy"] and "agreement_vs_reference" in b
    assert a["provider_fallback"] is False and b["provider_fallback"] is True  # no TensorRT here, and it says so
    assert b["agreement_vs_reference"]["agree_f1"] == pytest.approx(1.0)  # same model, same provider after fallback
    assert a["fps_pipelined"] > 0
    write_report(res, str(tmp_path))
    md = (tmp_path / "results.md").read_text()
    assert "FALLBACK" in md and "cpu_fp32" in md
    assert (tmp_path / "results.csv").exists() and (tmp_path / "results.json").exists()


def test_cli_hardware_and_usage():
    r = subprocess.run([sys.executable, "-m", "edgebench", "hardware"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "device_class" in r.stdout
    r = subprocess.run([sys.executable, "-m", "edgebench"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 1 and "Usage" in r.stdout
