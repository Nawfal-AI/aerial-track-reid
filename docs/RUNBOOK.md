# Runbook: what to run, where, and in which order

Each step says where it runs. "Laptop" means any CPU machine. "GPU machine" means a machine with an NVIDIA GPU, for example a university cluster node, a cloud instance or a Colab session. Steps 1 to 3 need nothing but Python and finish in minutes. Dataset names and file layouts below come from the public dataset descriptions. Check each one against your download, and check the licence before use.

## Step 1. Get the code (laptop)

1. Create an empty repository on GitHub, for example `aerial-track-reid`.
2. In GitHub Desktop choose File, then Clone repository, and clone it to a local folder.
3. Unzip the project archive and copy everything from the `aerial-track-reid` folder, including the hidden `.github` folder and `.gitignore`, into the cloned folder.
4. GitHub Desktop now lists the new files. Write a summary such as "Add aerial tracking and re-ID pipeline", commit, then choose Push origin.

## Step 2. Create the environment (laptop)

Open a terminal in the repository folder.

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Windows use `.venv\Scripts\activate` instead of the `source` line.

## Step 3. Verify the installation (laptop)

```
python -m pytest -q
python -m aerialtrack demo
```

All tests should pass. The demo prints three lines of metrics, one per tracker variant, and writes `outputs/demo/*.txt` and `outputs/demo/results.json`. The third variant (gallery relink) should show a higher IDF1 and fewer ID switches than the baseline. If this works, the tracker, gallery and metrics are functioning on your machine.

Optional: cross-check the metrics against TrackEval.

```
pip install git+https://github.com/JonathonLuiten/TrackEval.git
python -m pytest -q tests/test_trackeval_agreement.py
```

The test is skipped automatically when TrackEval is not installed.

## Step 4. Get the datasets (laptop to download, GPU machine to store)

Datasets are large. Download them where you will train.

Detector training data: VisDrone2019-DET. Ultralytics downloads and converts it by itself the first time you train with `VisDrone.yaml` (step 5). Nothing to do now.

Tracking evaluation data: VisDrone2019-MOT. Download the train and validation sets from the VisDrone dataset page on GitHub (search for "VisDrone-Dataset" under the VisDrone organisation). Expected layout after unzipping, one folder per split:

```
VisDrone2019-MOT-val/
  sequences/<sequence_name>/0000001.jpg, 0000002.jpg, ...
  annotations/<sequence_name>.txt
```

Each annotation line is: frame, target id, left, top, width, height, score, category, truncation, occlusion. Category 1 is pedestrian and 2 is people, 4 is car, 5 van, 6 truck, 9 bus. Score 0 marks regions to ignore.

Re-identification training data: one of PRAI-1581 (person re-identification from UAVs) or the person re-identification subset of UAV-Human. Find each dataset through its paper and project page, read the terms, and download it. Dataset layouts differ, so the common route is to arrange the images as one folder per person:

```
persons/0001/img_a.jpg, img_b.jpg, ...
persons/0002/...
```

and then convert to the layout used by this repository (laptop):

```
python scripts/convert_identity_folders.py persons data/reid
```

This creates `data/reid/train`, `data/reid/query` and `data/reid/gallery` with Market-1501 style names. Read the script header: the query and gallery split is a proxy protocol with artificial camera labels. If your dataset provides real camera or altitude labels, encode those in the file names instead (the pattern is `0007_c2s1_000451_00.jpg`, person id then camera id) and report results under the official protocol.

Optional extra for stronger evaluation: UAVDT video sequences.

## Step 5. Train the detector (GPU machine)

```
pip install -e ".[detect]"
python scripts/train_detector.py yolov8s.pt 100 1280 8 0
```

Arguments: starting weights, epochs, image size, batch size, GPU id. Training takes hours. The best weights end up in `runs/detector/visdrone/weights/best.pt`. Copy them to `models/detector.pt`.

The detector class ids of the VisDrone setup are: 0 pedestrian, 1 people, 2 bicycle, 3 car, 4 van, 5 truck, 6 tricycle, 7 awning tricycle, 8 bus, 9 motor. The configuration files track classes 0 and 1 (people). For vehicles, copy the config and set `classes: [3, 4, 5, 8]`.

Ultralytics is AGPL-3.0. Read the licensing note in the README.

## Step 6. Train the re-identification network (GPU machine)

```
pip install torch torchvision
pip install git+https://github.com/KaiyangZhou/deep-person-reid.git
python scripts/train_reid.py data/reid runs/reid 60 osnet_x0_25
```

Arguments: data root, output folder, epochs, architecture. torchreid prints rank-1 and mAP on your query and gallery every few epochs. Keep those numbers: they are the re-identification results for the README. The checkpoints are `runs/reid/model/model.pth.tar-<epoch>` and the script writes the number of training identities into `runs/reid/arch.txt` (second line), which you need in step 7.

Start with 3 epochs on a small subset to make sure the pipeline runs end to end before launching a long job.

## Step 7. Export to ONNX (GPU machine or laptop)

```
python scripts/export_onnx.py detector models/detector.pt 1280
python scripts/export_onnx.py reid runs/reid/model/model.pth.tar-60 osnet_x0_25 NUM_IDS models/osnet_reid.onnx
```

Replace `NUM_IDS` with the number from `arch.txt`. The re-identification export compares ONNX Runtime with PyTorch on random input and stops with an error if they disagree. After the detector export, `models/detector.onnx` sits next to the weights.

## Step 8. Run tracking on a sequence (laptop for a short test, GPU for speed)

Edit `configs/visdrone_onnx.yaml` so that `detector.model` and `embedder.model` point to your exported files. Then:

```
python -m aerialtrack track configs/visdrone_onnx.yaml data/VisDrone2019-MOT-val/sequences/uav0000086_00000_v outputs/run1
```

The first argument after `track` is the config, the second is a folder of frames or a video file, the third is the output folder. The result is `outputs/run1/<sequence_name>.txt` in MOTChallenge format. Add `-v` at the end to also write an annotated mp4.

Run this for each sequence you want to evaluate. The output file name is taken from the input folder name, so it matches the annotation file name.

## Step 9. Evaluate

Built-in metrics for one sequence (laptop):

```
python -m aerialtrack evalmot data/VisDrone2019-MOT-val/annotations/uav0000086_00000_v.txt outputs/run1/uav0000086_00000_v.txt
```

This prints MOTA, IDF1, ID switches, FN, FP, recall and precision. Use `-g vehicle` for the vehicle group.

Reference numbers with HOTA, over all sequences (laptop):

```
pip install git+https://github.com/JonathonLuiten/TrackEval.git
python scripts/prepare_trackeval.py data/VisDrone2019-MOT-val/annotations outputs/run1 outputs/trackeval person
python scripts/run_trackeval.py outputs/trackeval
```

Report the numbers from TrackEval in the README. The wrapper restores NumPy aliases that the old TrackEval code needs, so no patching is required.

Re-identification retrieval metrics with your exported model (laptop):

```
python -m aerialtrack evalreid configs/visdrone_onnx.yaml data/reid/query data/reid/gallery
```

## Step 10. Run the ablation that tells the story

Run steps 8 and 9 three times with three configurations and put the results in one table in the README.

1. Baseline: `with_reid: false` and `enabled: false` in the config.
2. Appearance in association only: `with_reid: true`, `enabled: false`.
3. Full system: `with_reid: true`, `enabled: true`.

Also report the effect of `sim_thresh` (try 0.6, 0.7, 0.8) and of `track_buffer` (30, 60, 120). State the hardware, the input size and the frame rate you achieved. If a result is worse than expected, keep it in the table and explain it. Honest negative results are worth more to a reader than a clean table.

## Step 11. Commit the results

Add the results table, a short demo GIF or mp4 link, and the limitations you observed to the README, then commit and push with GitHub Desktop. The `.gitignore` keeps model files, videos and outputs out of the repository.

## Troubleshooting

- `ModuleNotFoundError: ultralytics`: install the extra with `pip install -e ".[detect]"`.
- `ImportError: onnxruntime`: install it with `pip install onnxruntime` (or `onnxruntime-gpu` on a GPU machine, then set `providers` in the config).
- Many ID switches on real footage: lower `sim_thresh` only after checking the similarity distribution of same person and different person pairs. Increase `confirm_frames` if short false tracks get identities. Check detector recall on small objects first, because tracking cannot recover objects that are never detected.
- Slow inference: reduce `imgsz`, use FP16 on a GPU, or run the detector every second frame and let the Kalman filter bridge the gap.
- TrackEval raises `AttributeError: module numpy has no attribute float`: use `scripts/run_trackeval.py`, which handles this, instead of calling TrackEval's own scripts.
