# Theory: making a detector fast on edge hardware

This document explains the ideas behind the `edgebench` module and the files in `cuda/`.

## 1. Why edge is different

On a server the goal is usually throughput: many images per second, large batches. On a drone the goal is latency per frame at batch size 1, inside a power and thermal budget, with the camera, the flight controller and the network sharing the same small computer. A detector that runs at 40 FPS on a desktop GPU may run at 8 FPS on a Jetson, and at that point precision, preprocessing cost and memory copies matter as much as the network.

Three quantities are reported for every configuration: latency (milliseconds per frame, with percentiles because the slow frames are what a controller feels), accuracy loss relative to the full precision model, and power or energy per frame.

## 2. Number formats

- FP32: 32 bit floating point, the training default. Reference accuracy.
- FP16: 16 bit floating point. Half the memory traffic and, on GPUs with tensor cores, much higher arithmetic throughput. Usually loses almost no accuracy for detectors. Risk: overflow in layers with large activations.
- INT8: 8 bit integers. A quarter of the memory traffic of FP32 and the highest throughput on tensor cores and NPUs. It needs a mapping from real numbers to integers, so accuracy can drop and must be measured.

## 3. Quantization

Affine quantization maps a real value x to an integer q using a scale s and a zero point z:

```
q = clamp(round(x / s) + z, -128, 127)
x_approx = s * (q - z)
```

The scale decides which range of real values the 256 integer levels cover. Too wide a range wastes resolution. Too narrow a range clips large values. Choosing it is calibration:

- Min and max: cover everything seen. Simple, but one outlier stretches the range.
- Percentile: ignore the most extreme values.
- Entropy (KL divergence): choose the range whose quantized histogram is closest to the original distribution. Used by TensorRT's default calibrator.

Choices that matter for GPUs and NPUs:

- Symmetric (z = 0) versus asymmetric. TensorRT prefers symmetric.
- Per tensor versus per channel scales for weights. Per channel is more accurate for convolutions and well supported.
- Post training quantization (PTQ) needs only a few hundred unlabeled images for calibration. Quantization aware training (QAT) retrains the network with simulated quantization and recovers more accuracy, at the cost of a training run.

Two ways to give TensorRT an INT8 model:

1. Implicit: give it the FP32 model plus a calibration cache. TensorRT decides where to quantize.
2. Explicit: give it an ONNX model with QuantizeLinear and DequantizeLinear (QDQ) nodes that already carry the scales. This repository produces such a model with ONNX Runtime's static quantizer (`python -m edgebench quantize`). The scales are visible in the graph, the model also runs in ONNX Runtime on CPU for accuracy checks, and the same file can be used by other runtimes.

Two rules for honest INT8 results. First, calibrate on images that are not in the evaluation set, otherwise accuracy is inflated (the code refuses overlapping file names). Second, detection heads are often the most sensitive part: try keeping them in higher precision (the `exclude_patterns` argument) and report both.

Building an INT8 engine without scales is useful only for speed. The latency is realistic, the accuracy is meaningless. Never report accuracy from such an engine.

## 4. What TensorRT does when it builds an engine

TensorRT turns the ONNX graph into an engine specialised for one GPU model and one TensorRT version:

- Layer fusion: for example convolution, bias and activation become one kernel, which removes memory round trips.
- Kernel auto tuning: for each layer it times several implementations (tactics) on your GPU and keeps the fastest.
- Precision selection: layers run in the allowed precisions (FP32, FP16, INT8) and TensorRT inserts conversions where needed.
- Memory planning: activation buffers are reused across layers.

Consequences: engines are not portable between devices, so build on the Jetson you benchmark. The first build takes minutes and the result should be cached. A layer that is not supported in the requested precision silently runs in a higher one, which is why the per layer profile is worth reading.

## 5. Measuring correctly

A benchmark number is a claim. These rules make it a defensible one, and the code enforces the ones that can be enforced.

- Warm up first. The first iterations include lazy initialisation and clock ramp up.
- Batch size 1 for latency. Report p50, p95 and p99, not only the mean.
- Include preprocessing and postprocessing. The detector alone is not the system. The harness reports preprocess, inference and postprocess separately and as a total.
- State what is inside the timer. trtexec by default includes host to device and device to host copies. A number from the option that disables data transfers is a GPU compute number, not an end to end number.
- Fix the clocks. Jetson modules change frequency with the power mode and temperature. Set the power mode and lock clocks before measuring, record the mode, and watch for thermal throttling during long runs.
- Record which execution provider actually ran. ONNX Runtime can fall back to CPU if a GPU provider fails to load. Each result stores requested and active providers and is flagged when they differ.
- Record the device class. Every report says whether it ran on a Jetson, a desktop GPU or a CPU, and prints a warning when it was not a Jetson.
- Do not compare numbers across tools without care. trtexec, ONNX Runtime with the TensorRT provider and a hand written C++ pipeline measure different things.

## 6. Profiling and finding the bottleneck

The per layer profile from trtexec lists the time of every fused layer. Sorting by time answers where to spend effort. Amdahl's law bounds the gain: if the slowest layer takes 30 percent of the time, making it infinitely fast saves at most 30 percent. Typical findings and responses:

- A few large convolutions dominate: lower the input resolution, use a smaller model, or accept the cost. INT8 helps most here.
- Many small layers each take a similar time: launch overhead dominates. CUDA graphs and fewer, fused layers help.
- Reformat or conversion layers show up: precision changes between neighbouring layers. Fix the precision of that region.
- Time outside the network (resize, normalise, copies, NMS) rivals inference: optimise the pipeline, see the next section.

## 7. GPU preprocessing and overlapping stages

Preprocessing a 1920 by 1080 frame on the CPU (resize, pad, colour order, scale, layout change) can cost several milliseconds on an embedded CPU, a large fraction of a 20 ms frame budget. The kernel in `cuda/preprocess.cu` does the whole transform in one pass on the GPU: one thread per output pixel reads the four neighbouring source pixels, interpolates, writes the three colour planes in planar order, already divided by 255.

The kernel is memory bound, so the work is mostly reading 3 bytes per source pixel and writing 12 bytes per output pixel. Two design points follow from that:

- The shared arithmetic lives in `cuda/preprocess_ref.h` and is compiled for both the GPU and a CPU reference. The CPU reference is tested against OpenCV in this repository (difference below one grey level, which is OpenCV's own fixed point rounding), so the part that is easy to get subtly wrong is verified without a GPU.
- Copies and compute use different hardware engines. With pinned host memory and two CUDA streams, the copy of frame N+1 can run while the kernel for frame N runs. `bench_preprocess` measures one stream against two streams on your device. The same pattern extends to the whole pipeline: stream A preprocesses, the TensorRT engine runs on stream B via `enqueueV3`, and CUDA events order the hand over. The Python benchmark has a thread based three stage pipeline that demonstrates the same overlap idea on any machine.

## 8. Power and energy

On Jetson, `tegrastats` prints instantaneous power for several rails in milliwatts. Rail names differ between modules, so the monitor stores every rail and uses VDD_IN as the module total when it exists. Energy per frame is mean power times duration divided by the number of frames, and it is the number that determines flight time impact. On a desktop GPU `nvidia-smi` reports board power only, which excludes the CPU and the rest of the system, and the report says so. Measure power during a steady state run, not during the engine build.

## 9. Accuracy cost

The harness reports two numbers per variant:

- AP50 against labels: an all point interpolated average precision at IoU 0.5. It is not the COCO style mAP that Ultralytics prints, so never compare it with Ultralytics output. Comparing precisions of the same model under this one metric is valid.
- Agreement with the reference variant: treat confident detections of the first variant (normally FP32) as truth and report precision, recall and F1 of the other variant against them. It needs no labels and directly answers whether quantization changed what the model sees.

## 10. Qualcomm devices

Qualcomm Dragonwing boards run models mainly on an NPU (the Hexagon tensor processor), which wants quantized models: 8 bit activations and weights, or 16 bit activations with 8 bit weights. Qualcomm AI Hub is a cloud service that compiles a model for a chosen device, profiles it on a hosted device, and reports an estimated inference time, peak memory and the compute units used (NPU, GPU or CPU). Its quantization also works from calibration data. The profile is the service's measurement on a device it hosts, which is useful evidence but is not the same as running on your own board with your own pipeline, so label it as such. `edgebench/qaihub.py` wraps the compile and profile calls.

## 11. What a good result looks like

For each device and precision: latency mean and p50, p95, p99; FPS at batch 1; the stage breakdown; AP50 and agreement against the FP32 reference; power and energy per frame; the software versions and power mode; and one sentence on what was measured and what was not. A row that fell back to another provider, or ran on a different device class, is labelled as such and is not presented as the target device result.

## References

- NVIDIA, TensorRT developer guide (quantization, trtexec, profiling)
- Jacob et al., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference, CVPR 2018
- Wu et al., Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation, 2020
- ONNX Runtime documentation, quantization and execution providers
- Qualcomm AI Hub documentation
