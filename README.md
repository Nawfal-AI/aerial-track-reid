# aerial-track-reid

Detection, multi-object tracking and person re-identification for drone video.

The system detects people and vehicles in aerial footage, keeps a stable identity for each object across frames, and recovers that identity when a person is occluded or leaves and re-enters the view. It is built as a small, testable Python library with ONNX export paths for edge deployment.

A second module, `edgebench`, measures how fast and how accurate the detector is on edge hardware across precisions (FP32, FP16, INT8), with TensorRT, ONNX Runtime and Qualcomm AI Hub, and ships a CUDA preprocessing kernel. A third group of modules covers segmentation, active learning and retraining logic, vision language models, a GStreamer plugin and pipeline, 3D geometry, night and thermal handling, and privacy. Part 1 below covers tracking and re-identification, part 2 covers edge optimization, part 3 covers those additions.

On real VisDrone footage the baseline tracker reaches IDF1 40.02, and identity recovery with the simple colour embedder does not improve on it. Details and conditions are in the Part 1 results.

## Contents

- [Features](#features)
- [Installation and usage](#installation-and-usage)
- [Configuration](#configuration)
- [Part 1: tracking and re-identification](#part-1-what-the-tracking-system-does)
- [Part 2: edge optimization](#part-2-edge-optimization-edgebench-and-cuda)
- [Part 3: perception beyond boxes](#part-3-perception-beyond-boxes-segmentation-learning-loop-vlm-gstreamer-3d-night-privacy)
- [Repository layout](#repository-layout)
- [Using it on real footage](#using-it-on-real-footage)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)
- [References and acknowledgements](#references-and-acknowledgements)

## Features

- Multi-object tracking with identity recovery after occlusion
- Edge benchmarking with ONNX Runtime, INT8 quantization and TensorRT tooling
- Drift monitoring, active learning and retraining logic
- Privacy blurring, geocaging, ground geolocation and a GStreamer plugin

## Installation and usage

Prerequisites: Git and Python 3.10 to 3.13. No GPU and no dataset are needed for the demo and the tests.

```bash
git clone https://github.com/Nawfal-AI/aerial-track-reid.git
cd aerial-track-reid
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
python -m aerialtrack demo
python -m aerialtrack labdemo
python -m aerialtrack summarize
```

`labdemo` runs every CPU experiment of part 3 in about a minute and `summarize` turns the result files into `RESULTS.md`. For the edge module, `python -m edgebench hardware` works everywhere. The tests for it need `onnx`, which the dev extra installs.

On Windows, activate with `.venv\Scripts\activate` instead.

The demo prints one line per tracker variant and writes the prediction files and `results.json` to `outputs/demo`.

## Configuration

Settings live in YAML files in `configs/`. No `.env` file or environment variables are needed for the demo and the tests.

- `demo.yaml`: the synthetic demo
- `visdrone_ultralytics.yaml` and `visdrone_onnx.yaml`: tracking with your own models
- `visdrone_hist_baseline.yaml` and `visdrone_hist_gallery.yaml`: the settings behind the real VisDrone numbers
- `edge_bench.yaml`: the edge benchmark

Model weights and datasets are not included. See `models/README.md`.

## Part 1: what the tracking system does

Pipeline, one frame at a time:

```
frame -> detector -> boxes + scores
      -> appearance embedder -> one feature vector per box
      -> ByteTrack association (Kalman motion model + IoU + optional appearance)
      -> identity gallery (FAISS) -> long lived identity per person
      -> MOTChallenge file, annotated video, metrics
```

Components:

- Tracker: an independent ByteTrack implementation with a constant velocity Kalman filter, two stage association that also uses low score detections, and BoT-SORT style appearance fusion.
- Identity recovery: a gallery of per-identity appearance vectors searched with FAISS (NumPy fallback). A new track is matched against identities that are currently not visible and reuses an old identity if the cosine similarity is high enough.
- Detector back ends: Ultralytics YOLOv8 weights, or any YOLOv8 style ONNX export through ONNX Runtime.
- Embedders: a dependency free colour histogram baseline, and an ONNX Runtime wrapper for a trained network such as OSNet.
- Metrics: MOTA, IDF1 and ID switches, plus rank-k and mAP for re-identification. Official HOTA numbers come from TrackEval through the included wrapper scripts.
- Data: VisDrone-MOT reader, Market-1501 style re-identification folder reader, and a synthetic scenario generator for tests and the offline demo.

## Part 1 results (tracking and re-identification)

### Synthetic occlusion scenario (measured, offline)

Five people with distinct appearance walk behind a wide occluder. The occlusion lasts longer than the tracker buffer (20 frames), detections are noisy (jitter, 5 percent misses, low score boxes, false positives). Seed 0, 400 frames. HOTA, MOTA, IDF1 and ID switches below were computed with TrackEval, and the built-in metrics give the same MOTA, IDF1 and ID switch values.

- ByteTrack baseline: HOTA 62.04, AssA 48.49, IDF1 65.92, MOTA 84.79, ID switches 6
- ByteTrack plus appearance association only: identical to the baseline here, because the occlusion exceeds the buffer and no track is alive to be matched
- ByteTrack plus gallery identity recovery: HOTA 73.41, AssA 70.23, IDF1 85.00, MOTA 82.11, ID switches 1

Over 10 random seeds the mean IDF1 goes from 0.608 to 0.872 and the mean number of ID switches from 6.4 to 0.6, and recovery was at least as good as the baseline on every seed.

The trade-off is visible in MOTA: a new track is held back for 5 frames until its identity is decided, which costs some missed detections. This is a controlled check of the logic with colour-coded people. It says nothing about real-world accuracy.

### Real data: VisDrone (measured)

Run on a Tesla T4 on Kaggle. This is a desktop GPU, so none of these numbers describe Jetson or any other edge device.

Detector: YOLOv8s starting from COCO weights, trained on VisDrone2019-DET for 30 epochs at image size 640 with batch size 16. On the 548 validation images over 10 classes it reached mAP50 0.376 and mAP50-95 0.219. For the two person classes, mAP50 was 0.399 (pedestrian) and 0.308 (people).

Tracking: the first five sequences of VisDrone2019-MOT-val in name order, person only (pedestrian and people), evaluated with TrackEval. The embedder is the colour histogram test double, not a trained re-identification network.

| Metric | ByteTrack baseline | With identity gallery |
|---|---|---|
| HOTA | 31.36 | 29.41 |
| DetA | 25.55 | 23.56 |
| AssA | 38.66 | 36.80 |
| MOTA | 28.03 | 26.62 |
| IDF1 | 40.02 | 36.18 |
| ID switches | 278 | 190 |

The identity gallery did not improve tracking on real footage. It made fewer ID switches, but it also wrote fewer boxes (16627 against 18737), and HOTA, MOTA and IDF1 were all lower. It produced 94 identities where the ground truth has 295, which suggests that different people were often merged into one identity. The colour histogram is a likely reason, but this has not been tested.

IDF1 per sequence:

| Sequence | Baseline | With identity gallery |
|---|---|---|
| uav0000086_00000_v | 53.16 | 50.24 |
| uav0000117_02622_v | 23.20 | 19.50 |
| uav0000137_00458_v | 32.52 | 23.46 |
| uav0000182_00000_v | 11.03 | 10.30 |
| uav0000268_05773_v | 0.00 | 0.00 |

Both runs wrote no boxes for the last sequence, so its 1984 ground truth boxes count as misses. The cause has not been verified. It is included in the combined numbers.

Conditions to keep in mind:

- Settings: detector confidence 0.1, high detection threshold 0.5, new track threshold 0.6, track buffer 60 frames, gallery similarity threshold 0.75, 5 frames before an identity is assigned. The configurations are `configs/visdrone_hist_baseline.yaml` and `configs/visdrone_hist_gallery.yaml`.
- VisDrone ignored regions are not removed before scoring, so these numbers are not comparable with the official VisDrone benchmark.
- The result files are in `results/real`. The trained weights are not part of the repository.

## Part 2: edge optimization (edgebench and cuda)

Goal: an honest benchmark table of latency, accuracy loss and power for the detector across precisions and devices, plus the tooling to produce it.

What is included:

- Benchmark harness (`edgebench/bench.py`): runs several variants (provider, precision, model file) through ONNX Runtime at batch size 1, with warmup, p50, p95 and p99 latency, a split into preprocessing, inference and postprocessing, an optional three stage pipelined throughput, and accuracy (AP50 against labels and agreement with the first variant).
- Honest labelling: every result records the device class (jetson, desktop_gpu or cpu), requested versus active execution providers, and is flagged FALLBACK when a requested GPU provider did not run. The report prints a warning on any device that is not a Jetson.
- INT8 quantization (`edgebench/quantize.py`): post training QDQ quantization with calibration images, refuses calibration sets that overlap the evaluation set.
- TensorRT tooling (`edgebench/trt.py`): builds trtexec commands for FP32, FP16 and INT8 engines, and parses latency, throughput and the per layer profile to list the slowest layers.
- Power (`edgebench/power.py`): tegrastats on Jetson (all rails, VDD_IN as module total) and nvidia-smi on desktop GPUs, with energy per inference.
- CUDA preprocessing (`cuda/`): a letterbox and normalise kernel with a shared CPU reference, a benchmark that compares one and two CUDA streams, and a CMake build that skips the GPU parts when no CUDA toolkit exists.
- Qualcomm (`edgebench/qaihub.py`): list devices, compile and profile a model on a hosted Qualcomm AI Hub device.

What has been verified, and what has not:

- Verified by tests on a CPU laptop: the benchmark harness end to end including the fallback flag, INT8 QDQ quantization, accuracy metrics, the trtexec command builders and output parsers, the tegrastats parser, the pipelined executor, and the C++ CPU reference of the CUDA kernel against OpenCV (difference below one grey level of 255, padding geometry identical).
- Not run: anything that needs NVIDIA or Qualcomm hardware or services. No TensorRT engine was built, the CUDA kernel was not compiled, and the Qualcomm wrapper was not run, because the environment where this module was written had no GPU, no TensorRT, no CUDA compiler and no AI Hub account.
- No Jetson, desktop GPU or Qualcomm edge benchmark numbers exist yet. The table below is intentionally empty and will be filled by running docs/EDGE_RUNBOOK.md on real devices.

Results (to be measured, one line per device, precision and tool):

- Jetson (module and power mode to be stated): FP16 TensorRT, INT8 TensorRT. Not measured yet.
- Desktop NVIDIA GPU (not Jetson, labelled as such): FP16 and INT8 TensorRT. Not measured yet.
- Qualcomm Dragonwing via AI Hub (hosted device estimate): Not measured yet.

Run the harness on any machine to see the report format:

```
python -m edgebench hardware
python -m edgebench bench configs/edge_bench.yaml outputs/edge_run1
```

Details: docs/EDGE_RUNBOOK.md (step by step) and docs/EDGE_THEORY.md (quantization, TensorRT, benchmarking method, CUDA and streams, power).

## Part 3: perception beyond boxes (segmentation, learning loop, VLM, GStreamer, 3D, night, privacy)

A security drone has to do more than box people. It has to know where they are in metres, keep working at dusk, avoid filming the neighbours, improve as conditions change, and explain what it sees. Each topic below is implemented as a small module with CPU tests, and each says what is proven and what is not. docs/GAP_THEORY.md explains the ideas, and docs/LAB_RUNBOOK.md says what to run, where, and which result files to copy back.

- Instance segmentation
  - Code: `aerialtrack/segmentation.py`, `scripts/pseudo_masks.py`, `scripts/train_segmentation.py`
  - Tested on a CPU: GrabCut pseudo masks, mask IoU, YOLO segmentation labels
  - Needs real data or hardware to count as evidence: SAM backend, training, comparison with hand made masks
- Active learning and retraining loop
  - Code: `active.py`, `labelio.py`, `monitor.py`, `cycle.py`, `scripts/active_learning_experiment.py`, `scripts/drift_report.py`
  - Tested on a CPU: Selection strategies, Label Studio format round trip, PSI and KS drift, trigger and promotion gate
  - Needs real data or hardware to count as evidence: Real detector experiment, Label Studio server, shadow deployment
- Vision language models
  - Code: `aerialtrack/vlm.py`, `scripts/vlm_benchmark.py`
  - Tested on a CPU: Prompt variants, JSON parsing and repair, benchmark, event cascade (mock model)
  - Needs real data or hardware to count as evidence: Hugging Face backend, a real model benchmark
- GStreamer
  - Code: `gst/privacyblur`, `aerialtrack/gstream.py`, `scripts/gst_detect_stream.py`
  - Tested on a CPU: Plugin build and pixel level output, Python bridge to a file, pipeline strings
  - Needs real data or hardware to count as evidence: RTSP, Jetson elements, macOS
- 3D vision
  - Code: `aerialtrack/geometry3d.py`
  - Tested on a CPU: Projection, ground geolocation, triangulation, relative pose
  - Needs real data or hardware to count as evidence: Real flight logs and surveyed ground points
- Night and thermal
  - Code: `aerialtrack/lowlight.py`, `aerialtrack/vocyolo.py`, `scripts/prepare_infrared.py`, `scripts/train_lowlight.py`
  - Tested on a CPU: Night simulator, enhancement, thermal normalisation, VOC to YOLO
  - Needs real data or hardware to count as evidence: Training on LLVIP or HIT-UAV, real night footage
- Privacy
  - Code: `aerialtrack/privacy.py`, `gst/privacyblur`, `aerialtrack/events.py`
  - Tested on a CPU: Geocage, polygon projection, pixelation, person level blur, events
  - Needs real data or hardware to count as evidence: Real detector recall on people, legal review

### Part 3 results (synthetic only, logic checks)

All numbers below come from `python -m aerialtrack labdemo` and are stored in `results/offline`. They check that the code behaves as designed. None of them describes real footage or real hardware.

- Night and the colour cue: a colour histogram identifies people correctly 98 percent of the time in the synthetic daylight scene, 38 percent at half the light and 18 percent at a tenth (chance is 20 percent). Auto gamma plus CLAHE raises these to 88 percent and 67 percent.
- Drift monitoring: when the light falls to 15 percent at frame 400, the monitor raised an alert 24 frames later in all 8 runs, with 0 false alarms before the drop, and the trigger decided to retrain.
- Active learning, toy experiment on synthetic points, 20 seeds: the hybrid strategy beat random by 0.8 points of accuracy with a standard error of 0.4, and plain uncertainty sampling did not beat random. This shows the protocol, not savings on a real detector.
- Pseudo masks: GrabCut reached a mean IoU of 0.93 against 0.64 for the box itself on noisy coloured ellipses. This is an easy case and real aerial people will score lower.
- Geolocation: exact without pose noise. With 1 degree of yaw and pitch noise and 1 metre of position noise at 40 m altitude, the median ground error was 1.5 m looking down and 2.7 m at a 45 degree pitch.
- Privacy: all 78 synthetic persons outside the property were blurred, and the geocage rejected all 4 unsafe waypoints and paths in the check.
- VLM: the parser handled clean, fenced with trailing comma, truncated and prose replies. The backend was a mock that ignores the image, so the model accuracy numbers mean nothing and are not quoted. In the event cascade test, one person entering a zone and staying produced 2 model calls over 3000 frames, against 300 for calling once per second.

### Part 3 results on real data

The Part 3 modules have not been measured on real data yet. The detector and tracking results on VisDrone are listed under Part 1. docs/LAB_RUNBOOK.md lists each step. Real result files go in `results/real`, and `python -m aerialtrack summarize` writes them into `RESULTS.md` under a separate heading.

## Repository layout

```
aerialtrack/      part 1: tracking and re-identification
  boxes.py        box conversions, IoU, cosine distance, NMS
  kalman.py       Kalman filter over (cx, cy, aspect, height)
  tracker.py      ByteTrack style tracker with appearance fusion
  reid.py         embedders, identity gallery (FAISS), identity linker
  detector.py     Ultralytics and ONNX Runtime detectors, YOLOv8 decoding
  pipeline.py     frames -> detector -> embedder -> tracker -> linker
  metrics.py      MOTA, IDF1, ID switches, CMC rank-k, mAP
  data.py         VisDrone-MOT and Market-1501 style readers
  sim.py          synthetic occlusion scenario
  viz.py          annotated video output
  cli.py          command line interface
  geometry3d.py   pinhole camera, ground geolocation, triangulation, relative pose
  privacy.py      geocage, property polygon projection, pixelation, person level blur
  events.py       zone entry, loitering, stationary vehicle, new identity
  segmentation.py GrabCut and SAM pseudo masks, mask metrics, YOLO segmentation labels
  active.py       uncertainty, diversity and hybrid selection, toy experiment, pool loop
  labelio.py      Label Studio pre annotations and export conversion
  monitor.py      PSI and KS drift monitoring of frames, detections, embeddings
  cycle.py        retraining trigger, promotion gate, night drift simulation
  vlm.py          prompts, JSON parsing, VLM benchmark, event driven cascade
  lowlight.py     night simulator, enhancement, thermal normalisation
  vocyolo.py      VOC xml to YOLO conversion for infrared datasets
  gstream.py      GStreamer pipeline builders and appsink to appsrc bridge
  summary.py      result envelope, labdemo experiments, RESULTS.md writer
edgebench/        part 2: edge benchmarking
  bench.py        ONNX Runtime benchmark over variants, with fallback detection
  accuracy.py     AP50 and agreement with a reference model
  quantize.py     INT8 QDQ post training quantization
  trt.py          trtexec command builders and output parsers
  power.py        tegrastats and nvidia-smi power monitor
  hardware.py     device class and software versions
  pipeline.py     three stage threaded pipeline
  qaihub.py       Qualcomm AI Hub compile and profile
  report.py       JSON, CSV and plain text results
cuda/             letterbox and normalise CUDA kernel, CPU reference, stream benchmark, CMake
gst/privacyblur/  GStreamer video filter written in C (polygon pixelation)
results/          offline (synthetic) and real result files, plus RESULTS.md at the top level
notebooks/        a Kaggle or Colab notebook that lists the GPU runs in order (not run)
configs/          YAML configurations
scripts/          training, export, dataset conversion, TrackEval wrappers
tests/            unit and integration tests
docs/             theory and runbooks for all parts (GAP_THEORY.md, LAB_RUNBOOK.md for part 3), C++ integration notes
```

## Using it on real footage

1. Train or download a detector and a re-identification network (docs/RUNBOOK.md, steps 5 and 6).
2. Export both to ONNX (step 7).
3. Edit `configs/visdrone_onnx.yaml` so the model paths point to your files.
4. Run `python -m aerialtrack track configs/visdrone_onnx.yaml path/to/video_or_frames outputs/run1`.
5. Evaluate with `python -m aerialtrack evalmot annotations/seq.txt outputs/run1/seq.txt`, and with TrackEval for HOTA.

## How it works, in short

The Kalman filter predicts where each track will be in the next frame. The Hungarian algorithm assigns detections to tracks by minimising a cost built from box overlap, and optionally from appearance similarity. ByteTrack keeps low confidence detections in play for a second association round, which saves tracks during partial occlusion. When a track has been lost for longer than the buffer, motion alone cannot bring it back, so a re-identification embedding is used instead: a new track is compared with the stored appearance of identities that are not currently visible. docs/THEORY.md explains each step and the metrics.

## Limitations

- The offline demo is synthetic. Real aerial footage adds small objects, motion blur, camera motion, strong viewpoint change and look-alike clothing, all of which reduce embedding quality.
- The colour histogram embedder is a test double. A trained network on aerial person data is required for meaningful real-world re-identification.
- The tracker has no camera motion compensation. Fast drone motion will hurt IoU based association until that is added.
- Identity recovery uses appearance and elapsed time only. It does not yet use a spatial plausibility check or a one to one assignment across several simultaneous candidates. An identity belongs to only one track at a time, a rule added after a run on real footage produced the same identity twice in one frame.
- The detector training script and the TrackEval wrappers have been run on real VisDrone data. The re-identification training script and the ONNX export of a trained network have not been run.
- Real footage results use the colour histogram embedder only, on five validation sequences. They are a starting point, not evidence of good real-world re-identification.
- The C++ integration is described in docs/CPP_INTEGRATION.md and is not implemented in this repository.
- Night and thermal handling is tested on simulated darkness and a crude fake thermal image. No real night or infrared footage has been processed, and the infrared training study has not been run.
- Segmentation, active learning on a real detector, the vision language model backends, RTSP and Jetson GStreamer pipelines, and the real geometry check were not run, for lack of a GPU, datasets, devices or flight logs. Each is labelled in its module and in the Part 3 table.
- The Python GStreamer bridge copies every frame into NumPy memory. It is fine for prototyping and not a zero copy production path.
- The privacy filter depends on the detector finding every person. A missed person is not blurred, so streams that leave the device should use the blur everything outside mode. This is not legal advice.
- Part 2 has no hardware results yet, and the CUDA kernel, the TensorRT engine builds and the Qualcomm wrapper are untested because the required hardware and accounts were not available (see the verification list in Part 2).
- The edge benchmark measures a batch size of 1 through ONNX Runtime and trtexec. It does not yet include a C++ pipeline that feeds the CUDA preprocessing output directly into a TensorRT engine.

## Contributing

Bug reports and pull requests are welcome. For a major change, please open an issue first. Before you submit, install the development extra and run `python -m pytest -q`.

## License

This repository is released under the [MIT licence](LICENSE). Ultralytics YOLO is licensed under AGPL-3.0, and it is an optional dependency used only by `UltralyticsDetector` and the training and export scripts. If AGPL does not fit your use, export a detector from another framework to ONNX in the YOLOv8 output layout, or adapt `detector.py` for a different model family. Check the licence terms of each dataset before use or redistribution.

## References and acknowledgements

The tracking design builds on the ideas in the work below. The project also uses NumPy, SciPy, OpenCV, ONNX Runtime, FAISS, TrackEval and, optionally, Ultralytics.

- Zhang et al., ByteTrack: Multi-Object Tracking by Associating Every Detection Box, ECCV 2022
- Aharon et al., BoT-SORT: Robust Associations Multi-Pedestrian Tracking, 2022
- Zhou et al., Omni-Scale Feature Learning for Person Re-Identification (OSNet), ICCV 2019
- Luiten et al., HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking, IJCV 2021
- Du et al., VisDrone-MOT and VisDrone-DET challenge reports, ICCV workshops
- Kirillov et al., Segment Anything, ICCV 2023
- Settles, Active Learning Literature Survey, 2009
- Jia et al., LLVIP: A Visible-infrared Paired Dataset for Low-light Vision, ICCVW 2021
- Suo et al., HIT-UAV: A high-altitude infrared thermal dataset for UAV-based object detection, Scientific Data 2023
- Hartley and Zisserman, Multiple View Geometry in Computer Vision, 2003
- Jacob et al., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference, CVPR 2018
- NVIDIA TensorRT documentation (trtexec, quantization, profiling) and Qualcomm AI Hub documentation
