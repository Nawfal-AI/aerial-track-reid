# Theory: the seven additions that complete the perception stack

This document explains seven topics that were added after the tracking and edge parts: instance segmentation, active learning and the retraining loop, vision language models, a GStreamer plugin and pipeline, 3D vision, night and thermal conditions, and privacy. Each section says what the idea is, why a security drone needs it, where it lives in the code, and what the limits are. Every limit is stated on purpose, because the person presenting this work has to be able to defend it.

Status labels used throughout: "tested" means a test runs on a CPU laptop. "Synthetic" means the evidence comes from generated data and only shows that the logic works. "Not run" means the code was written but never executed because it needs a GPU, a dataset, hardware or an account.

## 1. Instance segmentation

Detection gives a box. Segmentation gives the pixels of each object. For a drone that watches a property this matters in three places. The foot point of a person is the lowest mask pixel, which is more exact than the bottom edge of a loose box and feeds ground geolocation. The crop used for appearance features contains less background, which makes re-identification features cleaner. And privacy blurring can cover a person instead of a rectangle around them.

Labels are the cost. Drawing a polygon per object takes about ten times longer than a box. The practical route is pseudo labeling: generate masks from boxes that already exist, then measure their quality on a small set of hand made masks.

Code: `aerialtrack/segmentation.py`. GrabCut runs inside each box with the outer ring marked as background and a core marked as probable foreground. Results are tested against the trivial baseline of using the box as the mask. A Segment Anything backend is written (box prompted) and was not run. Labels are written in the YOLO segmentation format (class and normalised polygon points), and `scripts/train_segmentation.py` trains a YOLOv8 segmentation model (not run).

Limits. GrabCut needs colour contrast between object and background. Aerial people are often 20 pixels tall and similar in colour to the ground, so expect much lower IoU than on the synthetic test, where the objects are clean ellipses. The quality number that matters is the one from `scripts/pseudo_masks.py` with the compare option on hand made masks. Training and validating on pseudo masks only measures agreement with the pseudo labeler.

## 2. Active learning, labeling and the retraining loop

A deployed detector meets new conditions: another season, another site, another camera. The loop is

```
monitor -> trigger -> select images -> label -> train -> gate -> shadow run -> promote or roll back
```

Each stage has a file.

Selecting (`active.py`). Labels are expensive, so choose the images that teach the most. Uncertainty sampling picks images where the detector's confidence scores sit near 0.5, measured as mean binary entropy. Its weakness is near duplicates, ten frames of the same hard crossing. Diversity sampling (k-center greedy over image features) covers different scenes but wastes labels on easy ones. The hybrid shortlists by uncertainty and then applies k-center inside the shortlist. An image with no detections looks certain but may hide misses, so `empty_score` gives such images a moderate value.

A toy experiment (logistic regression on synthetic points, 20 seeds) shows the evaluation protocol: learning curves, several seeds, a paired difference against random with its standard error. In that toy the hybrid beat random by about 0.8 points of accuracy with a standard error of about 0.4, which is roughly two standard errors, and plain uncertainty did not beat random at all. That is a reminder that active learning does not always win, and that a single curve proves nothing. `scripts/active_learning_experiment.py` runs the real version with YOLOv8n on VisDrone (not run).

Labeling (`labelio.py`). The current detector writes pre annotations as Label Studio tasks. Annotators correct boxes instead of drawing them. The export is converted back to YOLO lines. `annotation_effort` reports how many predicted boxes were kept, added or removed, which says how useful the pre annotations were. Tested on hand written JSON, not against a running Label Studio server.

Monitoring (`monitor.py`). Without labels, watch signals that need none: brightness, contrast, sharpness, detection confidence, detections per frame, embedding distance to a reference centroid. Compare a recent window with a reference window using the population stability index (PSI below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 large) and the Kolmogorov Smirnov test. Two guards matter in practice. A statistically significant but tiny shift is ignored through a minimum KS statistic. And a signal whose reference is almost constant makes PSI hypersensitive, because the quantile bins become hair thin, so the mean must also move by at least 10 percent. The second guard was added after the simulation produced false alarms from people walking through a static scene.

Deciding (`cycle.py`). `RetrainTrigger` turns drift plus labeling capacity into none, collect or retrain, with a cooldown so a noisy alarm does not start training every hour. `PromotionGate` lets a candidate replace the production model only if overall mAP50 improves by a margin, no class loses more than a tolerance, latency stays within budget on the target device, and the validation set is large enough. The gate exists because a model that is better on average can be worse on exactly the class that matters.

Limits. Drift is a reason to look, not proof that accuracy fell. The simulated detection delay (24 frames in every one of eight synthetic night runs, with no false alarms) says nothing about real footage. Shadow deployment and rollback are described but not implemented.

## 3. Vision language models for hazard analysis

A VLM can say "a person is standing at the back window" in words, which a detector cannot. It is also slow (seconds), costly, and capable of inventing things. Three design rules.

Ask for structured output and parse defensively (`vlm.py`). The prompt requests JSON in a fixed schema with a hazard flag, a category from a closed list, a severity and a one sentence reason. Models wrap JSON in prose, leave trailing commas, or stop mid string. `parse_response` extracts the block, repairs common defects, and falls back to keyword rules for free text, flagging it as a format failure so it cannot hide as silence.

Compare prompts on a benchmark. Four variants are provided: plain question, JSON schema, JSON schema with the tracker's event as context, and JSON with two worked examples. `benchmark` reports accuracy, precision, recall, F1, category accuracy, the false alarm rate on safe scenes (hallucination), format failure rate, repaired rate and latency. A model that invents hazards trains the operator to ignore alarms, so the false alarm rate is reported before accuracy. The benchmark needs at least 100 hand labeled images including hard negatives such as a person on the pavement next to the property.

Do not call the model on every frame (`EventCascade`). The tracker and rules (`events.py`) are the cheap always on stage. They report new identities, zone entries, loitering and stationary vehicles. The VLM is called only on those events, once per identity and kind within a cooldown, with the event text in the prompt. In the test, one person entering a zone and staying produced two calls over 3000 frames, against 300 for calling once per second.

Limits. The mock backend ignores image content, so its numbers check the parser and the plumbing only. The Hugging Face backend (SmolVLM, Qwen2.5-VL) is written and was not run. Small VLMs are weak at counting and at small objects seen from altitude, so test them on crops around the event, not only on the full frame.

## 4. GStreamer plugin and pipeline

Video on a drone platform flows through GStreamer: decode, convert, process, encode, send. Two pieces are provided.

A custom element, `gst/privacyblur` (C, GObject, `GstVideoFilter`). It pixelates everything outside (or inside) a polygon, works in place, accepts RGB, BGR, RGBA, BGRA, RGBx, BGRx and GRAY8, and exposes `polygon`, `normalized`, `mode`, `block-size` and `enabled` as properties. The polygon can change while the pipeline runs, so the flight controller can update it from the drone pose. Pixelation (block averaging) is used because it cannot be undone, unlike a light blur. Tested: it builds against GStreamer 1.24 and a pixel level test confirms that inside pixels are identical to a reference run and outside pixels are flat blocks, in several formats, with normalised coordinates, and with the element disabled.

Pipeline helpers and a bridge, `aerialtrack/gstream.py`. String builders produce gst-launch descriptions for a file or test source, RTSP in and out, and a Jetson variant with hardware decode and encode. `GstBridge` connects an appsink to a Python callback and an appsrc to the encoder, so a detector, tracker and drawing code can sit in the middle. The order matters: the blur element runs before the Python side, so detection and storage only ever see blurred pixels. `scripts/gst_detect_stream.py` ties it together.

Limits. RTSP sources and sinks, the Jetson hardware elements and macOS were not tested. The Python bridge copies each frame between native and NumPy memory, which costs time at high resolution. A production version would do detection in a native element or with zero copy buffers (for example DeepStream), and this repository does not claim that.

## 5. 3D vision

The drone knows its position (GPS), height and attitude (IMU). With a camera model that turns pixels into rays, and a flat ground assumption, a box in the image becomes a position on the ground.

Code: `aerialtrack/geometry3d.py`. A pinhole camera is built from the field of view. The camera pose comes from yaw and pitch. The foot point of a detection (bottom centre of the box) is back projected onto the ground plane, giving east and north coordinates in metres. The ground sample distance is altitude divided by focal length in pixels. Two view triangulation (DLT) recovers a 3D point from two images with known poses, and the essential matrix gives the relative pose of two views from matched points.

The synthetic geolocation experiment shows how errors behave. Without pose noise the result is exact. With 1 degree of yaw and pitch error and 1 metre of position and altitude error at 40 metres altitude, the median error was about 1.5 m looking straight down and about 2.7 m at a 45 degree pitch, with the 90th percentile at about 7 m in the oblique case. The oblique case is worse because a small pitch error moves the ray's ground intersection a long way at a shallow angle.

Why it matters: a position in metres lets the system test a person against the property boundary on the ground, link detections from two passes of the drone, and give the operator a location.

Limits. Flat ground, no lens distortion, pose taken as known. Real systems need calibration, time synchronisation between camera and IMU, and a terrain model. No real flight logs were used.

## 6. Night and thermal conditions

At night a visible camera records few photons, so the image is dark and noisy. Simply brightening it amplifies the noise along with the signal. Thermal (long wave infrared) cameras see emitted heat, work in total darkness, and show people as bright shapes, but carry no colour and little texture.

Code: `aerialtrack/lowlight.py`. A night simulator works in linear light, scales the exposure, adds shot noise (grows with signal) and read noise, and encodes back to 8 bit. Enhancement is automatic gamma to a target brightness and CLAHE on the lightness channel. `adaptive_preprocess` enhances only frames that are dark, and `python -m aerialtrack track ... -e` switches it on. Thermal helpers normalise raw 16 bit frames with percentile clipping and can flip white hot to black hot, because a detector trained on one polarity transfers poorly to the other.

Measured on the synthetic scene: a colour histogram identifies people correctly 98 percent of the time in daylight, falls to about 38 percent at half the light and to chance level at a tenth, and gamma plus CLAHE recovers it to about 88 percent at half the light and about 67 percent at a tenth. So the colour cue fails quickly in the dark, enhancement helps, and neither gives back what the sensor never recorded. For thermal the colour cue does not exist, so a learned re-identification network trained on infrared is required.

Training study (not run): `scripts/prepare_infrared.py` converts LLVIP or HIT-UAV from VOC xml to YOLO, and `scripts/train_lowlight.py` compares a day RGB model, an RGB model trained with random darkening, and an infrared model, evaluating on infrared and on darkened RGB. LLVIP is a fixed street camera, not a drone, so state that when quoting results.

## 7. Privacy: geofencing and blurring

A security drone over a home films neighbours. Privacy has to be a property of the system, not a promise.

Geocage (`privacy.py`). The flight volume is a polygon in metres plus minimum and maximum altitude and a safety margin. A waypoint is allowed only if it is inside and far enough from the boundary, and a path is allowed only if every sample along it is. This is a planner check. A certified geofence also needs an independent enforcement layer in the flight controller.

Blurring. The property outline on the ground is projected into the image using the drone pose (`project_polygon_to_image`). Three modes: blur everything outside the property, blur only people whose foot point is outside it, or blur all people for streams that go to a third party. The GStreamer element does the first mode in the video path. Pixelation is used because it is irreversible. No face recognition is performed anywhere.

Order matters: blur before anything is stored or transmitted. In the synthetic test every person outside the property was blurred, and a person inside could be partly blurred when their box overlapped one outside, which errs on the safe side.

Limits. The polygon projection returns nothing if a vertex is behind the camera, and a full version would clip against the image plane. The person mode depends on the detector finding every person, and a missed detection is an unblurred person, so the whole image mode is the safe default for streams that leave the device. Legal requirements (for example Swiss data protection law) are outside this repository and need a lawyer.
