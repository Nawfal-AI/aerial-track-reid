"""Command line interface: python -m edgebench <command> ..."""
from __future__ import annotations

import json
import os
import sys

USAGE = """Usage: python -m edgebench <command> ...

  hardware                                    print what this machine is
  bench CONFIG OUTDIR                         run the ONNX Runtime benchmark described in CONFIG (YAML)
  quantize MODEL CALIB_DIR OUT [SIZE] [N]     INT8 QDQ quantization from calibration images
  trt-build ONNX ENGINE PRECISION [CACHE]     build a TensorRT engine with trtexec (fp32, fp16, int8)
  trt-bench ENGINE OUTDIR [profile]           benchmark an engine with trtexec, optionally per layer
  power-test SECONDS                          sample power for a few seconds (checks your setup)
  qaihub-devices                              list Qualcomm AI Hub devices
  qaihub-profile ONNX DEVICE SIZE OUTJSON     compile and profile on a hosted Qualcomm device
"""


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if not a:
        print(USAGE)
        return 1
    cmd, rest = a[0], a[1:]
    if cmd == "hardware":
        from .hardware import collect_hardware_info

        print(json.dumps(collect_hardware_info(), indent=2))
    elif cmd == "bench" and len(rest) >= 2:
        import yaml

        from .bench import run_benchmark
        from .report import write_report

        with open(rest[0], encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        result = run_benchmark(cfg)
        write_report(result, rest[1])
        print(open(os.path.join(rest[1], "results.md"), encoding="utf-8").read())
    elif cmd == "quantize" and len(rest) >= 3:
        from .quantize import list_images, quantize_int8

        size = int(rest[3]) if len(rest) > 3 else 1280
        n = int(rest[4]) if len(rest) > 4 else 200
        imgs = list_images(rest[1])[:n]
        print(json.dumps(quantize_int8(rest[0], rest[2], imgs, size), indent=2))
    elif cmd == "trt-build" and len(rest) >= 3:
        from . import trt

        exe = trt.find_trtexec()
        if not exe:
            sys.exit("trtexec not found. Install TensorRT (on Jetson it ships with JetPack).")
        cmd_line = trt.build_command(rest[0], rest[1], rest[2], calib_cache=rest[3] if len(rest) > 3 else None, exe=exe)
        print(" ".join(cmd_line))
        trt.run(cmd_line, log_path=rest[1] + ".build.log")
        print("Engine written to", rest[1])
    elif cmd == "trt-bench" and len(rest) >= 2:
        from . import trt

        exe = trt.find_trtexec()
        if not exe:
            sys.exit("trtexec not found.")
        os.makedirs(rest[1], exist_ok=True)
        prof = os.path.join(rest[1], "profile.json") if len(rest) > 2 and rest[2] == "profile" else None
        text = trt.run(trt.bench_command(rest[0], profile_json=prof, exe=exe), log_path=os.path.join(rest[1], "trtexec.log"))
        out = {"engine": rest[0], "summary": trt.parse_trtexec_output(text)}
        if prof and os.path.exists(prof):
            out["slowest_layers"] = trt.parse_profile_json(prof)
        with open(os.path.join(rest[1], "trt_results.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(json.dumps(out, indent=2))
    elif cmd == "power-test":
        import time

        from .power import PowerMonitor

        m = PowerMonitor("auto")
        print("backend:", m.backend)
        with m:
            time.sleep(float(rest[0]) if rest else 3.0)
        print(json.dumps(m.summary(), indent=2))
    elif cmd == "qaihub-devices":
        from . import qaihub

        print("\n".join(qaihub.list_devices()))
    elif cmd == "qaihub-profile" and len(rest) >= 4:
        from . import qaihub

        res = qaihub.profile(rest[0], rest[1], int(rest[2]))
        qaihub.save(res, rest[3])
        print(json.dumps(res, indent=2))
    else:
        print(USAGE)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
