# Edge runbook: what to run, where, and in which order

This runbook covers project 2. It takes the detector from project 1 (an FP32 ONNX file at `models/detector.onnx`, see docs/RUNBOOK.md steps 5 and 7) and produces an honest table of latency, accuracy loss and power across precisions and devices.

Where each step runs:
- Laptop: any CPU machine, no GPU needed.
- Desktop GPU: a PC or server with an NVIDIA GPU, the CUDA toolkit and TensorRT.
- Jetson: an NVIDIA Jetson module (for example Orin) with JetPack.
- Cloud: Qualcomm AI Hub, needs an account.

Hardware that was not available is simply left out of the final table, and the table says so. Never fill a Jetson row with numbers from another device.

## Step 1. Install and verify (laptop)

```
pip install -e ".[dev]"
python -m pytest -q
python -m edgebench hardware
```

The last command prints what the machine is and a `device_class` of `jetson`, `desktop_gpu` or `cpu`. Every report carries this label.

## Step 2. Prepare data (laptop or GPU machine)

You need three things from project 1:

1. `models/detector.onnx`: the FP32 detector exported at the image size you will deploy.
2. Evaluation images and YOLO format labels with matching file names (for example the VisDrone validation split after Ultralytics has converted it). Check the actual folder names on your machine.
3. Calibration images for INT8: a few hundred images from the training split. They must not appear in the evaluation folder. The tool refuses overlapping file names.

Edit `configs/edge_bench.yaml` so the paths point to your files, and set `imgsz` to the size of the export.

## Step 3. Baseline on CPU (laptop)

Keep only the first variant in the config, or leave all of them: variants whose provider is not available fall back to CPU and are marked FALLBACK in the report, so they cannot be mistaken for GPU results.

```
python -m edgebench bench configs/edge_bench.yaml outputs/edge_cpu
```

The command writes `results.md` (one readable line per variant), `results.csv` and `results.json` into the output folder and prints the summary. This is your FP32 reference and the first row of the table.

## Step 4. INT8 quantization (laptop or GPU machine)

```
python -m edgebench quantize models/detector.onnx data/VisDrone/train/images models/detector_int8_qdq.onnx 1280 300
```

Arguments: input model, calibration image folder, output model, image size, number of calibration images. The output is a QDQ model. To keep the detection head in FP32, use the Python function `quantize_int8` with `exclude_patterns` (for example the last convolutions of the head) and compare both versions. Report both.

Add the quantized file as a variant in the config (the example config has one) and rerun step 3 to see its accuracy on CPU first. If AP50 or agreement collapses on CPU, fix that before touching TensorRT.

## Step 5. TensorRT engines (desktop GPU or Jetson)

Build the engines on the device you will benchmark, since engines are device specific.

```
python -m edgebench trt-build models/detector.onnx engines/fp16.plan fp16
python -m edgebench trt-build models/detector_int8_qdq.onnx engines/int8.plan int8
```

The first build takes minutes. The command prints the exact trtexec call it makes and writes a build log next to the engine. If trtexec is not found, install TensorRT (on a Jetson it ships with JetPack, usually under /usr/src/tensorrt/bin).

Benchmark each engine, with the per layer profile:

```
python -m edgebench trt-bench engines/fp16.plan outputs/trt_fp16 profile
python -m edgebench trt-bench engines/int8.plan outputs/trt_int8 profile
```

Each folder gets `trt_results.json` with latency percentiles, GPU compute time, throughput and the ten slowest layers. Note that the default includes host to device and device to host copies. Say so when you report.

## Step 6. Full benchmark with accuracy and power (desktop GPU or Jetson)

On a desktop GPU install `onnxruntime-gpu` (matching your CUDA and TensorRT versions). On a Jetson, check which ONNX Runtime build with GPU support is available for your JetPack version, since this changes between releases. If no build with the TensorRT provider is available, use the trtexec numbers from step 5 for latency, and measure accuracy through ONNX Runtime on CPU or CUDA with the QDQ model. Be explicit in the table about which tool produced which column.

Check power measurement before relying on it:

```
python -m edgebench power-test 5
```

On a Jetson this should print `tegrastats` as the backend and a list of rails. On a desktop GPU it prints `nvidia-smi` and says that the figure is GPU board power only. Then:

```
python -m edgebench bench configs/edge_bench.yaml outputs/edge_gpu
```

Read `results.md`. Any line that says FALLBACK means the requested provider did not run, and that line must not go into the GPU table.

## Step 7. Jetson specific preparation

Do this before step 5 and 6 on a Jetson, otherwise the numbers move around.

1. Choose and record a power mode, for example the maximum performance mode with the nvpmodel tool, and note its name in your report.
2. Lock the clocks with the jetson_clocks tool so frequency does not change during the run.
3. Use the same cooling for every run and check that temperature stays stable over a long run. Thermal throttling shows up as latency that grows over time.
4. Close other heavy processes. Record the JetPack and TensorRT versions (the hardware command captures them).

## Step 8. Find the bottleneck and act on it (any GPU)

Open `outputs/trt_fp16/trt_results.json` and look at `slowest_layers`. Then decide:

- If a handful of convolutions dominate, try a smaller input size or the INT8 engine.
- If the benchmark shows preprocessing as a large share of the total (it is listed separately in `results.md`), move preprocessing to the GPU with the kernel in step 9.
- If many tiny layers are listed, look at fusion and CUDA graphs.

Write down what you changed and the before and after numbers. A single clear before and after is worth more than a long list of settings.

## Step 9. CUDA preprocessing kernel (desktop GPU or Jetson, needs the CUDA toolkit)

The CPU reference is always built and tested. The GPU kernel builds when CMake finds a CUDA compiler.

```
cmake -S cuda -B cuda/build
make -C cuda/build
./cuda/build/bench_preprocess 1920 1080 1280 200
```

Arguments: source width, source height, network input size, iterations. The program prints the CPU reference time, checks that the GPU output equals the CPU reference (expect a difference of about 1e-6 or smaller), and compares one stream with two streams. Record the three timings in your report. The CUDA files were written without access to a GPU and have not been compiled in the environment where this repository was generated, so treat the first build as part of the work: fix any compile error, confirm the correctness line, then use the numbers.

Next step after that is to feed the kernel output buffer directly to the TensorRT engine on the same stream so the frame never returns to the CPU, which needs a small C++ host program using the TensorRT runtime API. The design is in docs/EDGE_THEORY.md section 7.

## Step 10. Qualcomm (cloud)

```
pip install qai-hub
```

Create an account and configure your API token as described in the AI Hub documentation. Then:

```
python -m edgebench qaihub-devices
python -m edgebench qaihub-profile models/detector.onnx "DEVICE NAME FROM THE LIST" 1280 outputs/qaihub_profile.json
```

Choose a Dragonwing device from the list if one is offered. At the time of writing, public AI Hub profile jobs showed Dragonwing IQ-9075 and RB3 Gen 2 boards among the hosted devices, but availability and names change, so trust the list your account returns. NPU execution needs a quantized model, so for a fair NPU result quantize through AI Hub with calibration data (see its documentation), then profile. The result is the service's estimate on a hosted device, so label it "Qualcomm AI Hub hosted device estimate", with the device name, runtime and the AI Hub version shown on the job page. The wrapper in `edgebench/qaihub.py` was written from the public API and has not been run without an account, so expect to adjust the input name or options for your model.

## Step 11. Fill in the table and publish

Create one result entry per row, with these fields and nothing hidden:

- Device and device class, power mode, software versions
- Precision and tool (trtexec, ONNX Runtime with TensorRT, ONNX Runtime CUDA, AI Hub)
- Latency mean, p50, p95, p99, and FPS at batch size 1
- What the timer includes (copies, preprocessing, postprocessing)
- AP50 and agreement with FP32, and the calibration set used
- Mean power and energy per frame, and the power backend

Put the table in the README, link the raw `results.json` files in an `results` folder, and keep a short limitations paragraph. Typical honest statements: "no Jetson was available, so rows marked desktop GPU are not Jetson results", "INT8 head kept in FP16", "Qualcomm figures are AI Hub estimates".

## Troubleshooting

- A variant shows FALLBACK: the requested ONNX Runtime provider is not installed or failed to load. Install the matching `onnxruntime-gpu`, check the CUDA and TensorRT versions, and read the provider warnings printed at start.
- TensorRT engine build fails on an INT8 QDQ model: update TensorRT, and make sure the model was exported with a fixed input size and a recent opset.
- INT8 accuracy collapses: calibrate with more and more varied images, try the percentile or minmax method, exclude the detection head from quantization, and check that calibration images are preprocessed exactly like inference (the tool uses the same function).
- Latency grows during a long run on a Jetson: thermal throttling. Improve cooling or report the sustained number.
- tegrastats shows no VDD_IN rail: the report then sums rails and notes that this may double count. Check your module's documentation for the right total rail.
- trtexec output wording differs from the parser's expectations: the parser is tolerant, and the raw log is saved next to the results, so read the numbers from the log and report an issue or adjust `edgebench/trt.py`.
