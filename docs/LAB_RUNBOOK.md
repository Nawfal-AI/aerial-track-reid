# Lab runbook: what to run, where to run it, and which results go back into the project

This runbook covers the seven additions (segmentation, active learning and the retraining loop, vision language models, GStreamer, 3D vision, night and thermal, privacy). It follows the same rule as the other runbooks: every step names the machine it runs on, and every result is labelled by what produced it.

Machines:
- Laptop: any CPU machine. A MacBook Pro M3 is enough for steps 1 to 4. It cannot run CUDA or TensorRT.
- GPU machine: a machine with an NVIDIA GPU. A Kaggle notebook with a GPU and internet enabled is enough for steps 5 to 9. Colab or a university node also works.
- Jetson: only needed for claims about Jetson. Nothing in this runbook produces a Jetson number.

Result files. Every experiment writes a JSON file with the same envelope: kind, data_source (synthetic or real), device_class, hardware, date, notes and metrics. Files from the laptop steps go to `results/offline` and are all marked synthetic. Files from real data go to `results/real`. The command `python -m aerialtrack summarize` reads both folders and writes `RESULTS.md`, a plain bullet list with real and synthetic results in separate sections.

Never copy a result into `results/real` unless it came from real footage or real hardware, and never edit a number by hand.

## Step 1. Install and verify (laptop)

```
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
```

Expected: all tests pass. Some tests are skipped automatically when their tool is missing: the GStreamer tests need GStreamer and a C compiler, the TrackEval tests need TrackEval. Skipped is not failed, but run them at least once on a Linux machine so the plugin is proven there.

## Step 2. Run every CPU experiment and write the summary (laptop)

```
python -m aerialtrack labdemo
python -m aerialtrack summarize
```

`labdemo` takes about one to three minutes. It writes eight files into `results/offline`: tracking, lowlight, active_learning, drift, vlm_mock, geolocation, privacy and segmentation. `summarize` writes `RESULTS.md`. Commit both the JSON files and `RESULTS.md` if you want the synthetic evidence visible in the repository, and keep the labels. These numbers show that the logic works as designed. They are not evidence about real footage.

## Step 3. Build and test the GStreamer plugin (Linux laptop or GPU machine)

Ubuntu or Debian packages:

```
sudo apt install build-essential pkg-config libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-libav python3-gi gir1.2-gst-plugins-base-1.0
make -C gst/privacyblur
export GST_PLUGIN_PATH=$PWD/gst/privacyblur
gst-inspect-1.0 privacyblur
python -m pytest -q tests/test_gst_privacyblur.py tests/test_gstream.py tests/test_gst_script.py
```

`gst-inspect-1.0` must list the properties polygon, normalized, mode, block-size and enabled. The three test files check the pixel output.

On a Mac the same idea works with Homebrew (`brew install gstreamer pkg-config`) but it has not been tested. If the build fails there, build on Linux or in a Docker container.

Try it on a test source and on your own video:

```
python scripts/gst_detect_stream.py test outputs/blur_test.mp4 -f 90
python scripts/gst_detect_stream.py my_video.mp4 outputs/blurred.mp4
```

To blur everything outside a property polygon, add `-p` with the corners as `x,y;x,y;...` in pixels, or add `-n` as well to give the corners as fractions of the frame size. For a detector and tracker in the middle, add `-c configs/visdrone_onnx.yaml`. RTSP, display and Jetson pipelines are not tested. Check them step by step with `gst-launch-1.0` before trusting them.

Without GStreamer, the Python filter does the same job on a file:

```
python -m aerialtrack privacy my_video.mp4 outputs/blurred.mp4 "100,80;500,80;500,400;100,400"
```

## Step 4. Check drift monitoring on two real videos (laptop)

Take two videos from the same camera or similar footage: one in daylight, one at dusk or from a different site.

```
python scripts/drift_report.py day.mp4 dusk.mp4 5 real
```

It prints PSI and KS per signal and writes `results/real/drift_report.json`. A real result needs the two videos to be genuinely different conditions. Two clips of the same afternoon should come out stable, and that is a useful sanity check to include.

## Step 5. Train the detector and run tracking on real footage (GPU machine)

Follow docs/RUNBOOK.md steps 5 to 7 (detector training, re-ID training, ONNX export, tracking on VisDrone-MOT). Then score with TrackEval and keep the result:

```
python scripts/run_trackeval.py outputs/trackeval results/real/trackeval_visdrone.json real
```

Copy `results/real/trackeval_visdrone.json` back to the project. State the dataset split, detector and embedder in the README next to the number.

For dark footage add `-e` to the track command to enhance dark frames before detection, and compare the two runs.

## Step 6. Night and thermal study (GPU machine)

1. Download LLVIP (paired visible and infrared images, one class, person). Check its licence and download terms.
2. Convert it:

```
python scripts/prepare_infrared.py llvip /path/to/LLVIP outputs/llvip_yolo
```

3. Train and evaluate three models (about one to two hours on a T4 with 50 epochs at 640):

```
python scripts/train_lowlight.py outputs/llvip_yolo 50 640 0
```

It writes `results/real/lowlight_rgb_day.json`, `lowlight_rgb_night_aug.json` and `lowlight_infrared.json`. Copy all three back. Describe them as LLVIP street camera results, not drone results.

HIT-UAV is an infrared aerial dataset and is closer to the drone case. `prepare_infrared.py hituav` converts it, but its folder layout varies, so pass the xml and image folders explicitly and split train and validation by sequence.

## Step 7. Segmentation (laptop for masks, GPU machine for training)

1. Make pseudo masks from existing YOLO detection labels (laptop, CPU):

```
python scripts/pseudo_masks.py IMAGES LABELS outputs/seg_labels grabcut 500
```

2. Draw 30 to 50 masks by hand with the polygon tool in Label Studio, export them as YOLO segmentation labels into `outputs/hand_labels`. Use the same image names.
3. Measure the pseudo mask quality:

```
python scripts/pseudo_masks.py -c outputs/seg_labels outputs/hand_labels IMAGES
```

This writes `results/real/pseudo_mask_quality.json`. Report it. If the mean IoU is poor, say so and use the Segment Anything option on the GPU machine instead (`grabcut` replaced by `sam`).
4. Train a segmentation model (GPU machine):

```
python scripts/train_segmentation.py data_seg.yaml yolov8n-seg.pt 50 1280 0
```

## Step 8. Active learning on a real detector (GPU machine)

After VisDrone2019-DET has been downloaded and converted by Ultralytics (first run of `train_detector.py`):

```
python scripts/active_learning_experiment.py TRAIN_IMAGES TRAIN_LABELS VAL_YAML 300 300 4 25 3 0
```

This trains many small models, so first run it with one seed and few epochs to see that it works. The files are `results/real/active_learning_<strategy>_seed<k>.json` and `active_learning_real.json`. The claim to make at the end is the paired difference against random with its standard error. If the hybrid strategy does not beat random, report that. The toy experiment already shows that uncertainty sampling alone may not.

The labeling half of the loop (Label Studio) is plain format conversion. To try it, start Label Studio, create a project with the config from `aerialtrack.labelio.ls_label_config`, import tasks written by `yolo_to_ls_tasks`, correct some boxes, export JSON and convert it with `labelstudio_export_to_yolo`. This has not been run against a live server.

## Step 9. Vision language model benchmark (GPU machine)

1. Collect 100 to 200 images from drone footage or public aerial security style images. Label each one: hazard yes or no, category, and the tracker event if there is one. Include hard negatives. Write one JSON object per line into `cases.jsonl`.
2. Check the offline plumbing first:

```
python scripts/vlm_benchmark.py mock
```

3. Run a real model:

```
python scripts/vlm_benchmark.py hf HuggingFaceTB/SmolVLM-Instruct cases.jsonl images cuda
python scripts/vlm_benchmark.py hf Qwen/Qwen2.5-VL-3B-Instruct cases.jsonl images cuda
```

Each writes `results/real/vlm_<model>.json` with all four prompt variants. The first run may need small changes for the model's chat template. Copy the files back and report accuracy together with the false alarm rate and the latency.

## Step 10. 3D geometry on real data (laptop)

The geometry code needs real inputs to count as evidence: drone altitude, yaw and pitch for a frame, the camera field of view, and a few ground points with known coordinates (for example four marked corners of a lawn measured with a tape or a phone GPS). Project the known points with `aerialtrack.geometry3d.project`, compare with where they appear in the image, and back project clicked pixels with `locate_detection_on_ground`. Report the median error in metres and how many points were used. No script is provided because the input format depends on your drone's log.

## Step 11. Put the results back and publish

1. Copy every JSON file from the GPU machine into `results/real` in the repository (on Kaggle, download them from the notebook output).
2. Run:

```
python -m aerialtrack summarize
python -m pytest -q
```

3. Open `RESULTS.md`. Real results appear in the first section, synthetic in the second.
4. Update the results sections of README.md by hand with the real numbers and the conditions (dataset, split, model, hardware). Then commit and push.

## Which result file comes from which step

- Step 2, laptop: `results/offline/*.json` (synthetic)
- Step 4, laptop: `results/real/drift_report.json`
- Step 5, GPU: `results/real/trackeval_visdrone.json`
- Step 6, GPU: `results/real/lowlight_*.json`
- Step 7, laptop and GPU: `results/real/pseudo_mask_quality.json`, `results/real/segmentation_*.json`
- Step 8, GPU: `results/real/active_learning_*.json`
- Step 9, GPU: `results/real/vlm_*.json`
- Jetson, TensorRT and CUDA numbers: see docs/EDGE_RUNBOOK.md, and they need the hardware

## What this runbook cannot give you

- Any Jetson, TensorRT FP16 or INT8, CUDA kernel or Qualcomm number. Those need the devices.
- Production experience and a Swiss work permit. A repository cannot supply either.
