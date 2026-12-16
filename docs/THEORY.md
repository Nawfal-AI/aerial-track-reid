# Theory: how detection, tracking and re-identification fit together

This document explains the ideas behind each stage of the pipeline and where to find them in the code.

## 1. The problem

A drone camera produces a video. For each frame we want the position of every person and vehicle (detection), a label that stays the same for one object from frame to frame (tracking), and the ability to give the same label back to a person who disappeared and returned (re-identification, or re-ID).

The aerial viewpoint makes each stage harder than on street level video. Objects are small, often only 10 to 40 pixels tall. The camera moves. People look similar from above. And occlusion by trees, buildings and vehicles is frequent.

## 2. Detection

A detector is a neural network that outputs a set of boxes, each with a confidence score and a class. For a YOLOv8 model the raw output has shape (4 + number of classes, number of anchors). Each column holds a box as centre x, centre y, width, height, followed by one score per class.

Post processing, implemented in `detector.py`:

1. The image is resized to a square input with its aspect ratio preserved (letterboxing), so the network always sees the same size.
2. Columns whose best class score is below a confidence threshold are dropped. The threshold is kept low (0.1) because the tracker uses weak detections too.
3. Non-maximum suppression removes duplicate boxes. Boxes are sorted by score. The best box is kept and every box with IoU above a threshold is removed. This repeats until no boxes are left. NMS runs per class.
4. Box coordinates are mapped back from the letterboxed input to the original image (subtract the padding, divide by the resize ratio).

IoU (intersection over union) of two boxes is the area of their overlap divided by the area of their union. It is 1 for identical boxes and 0 for disjoint ones.

Small objects need input resolution. A person 15 pixels tall in a 1920 pixel wide frame is 8 pixels tall when the frame is shrunk to 1024 or less. That is why the default detector settings use an input size of 1280.

## 3. Motion model: the Kalman filter

Each track carries a belief about its box: the state

```
x = (cx, cy, a, h, vcx, vcy, va, vh)
```

holds the centre, the aspect ratio a = width / height, the height, and the rate of change of each of those. The belief is a Gaussian with mean x and covariance P.

Two steps repeat every frame (`kalman.py`).

Predict. A constant velocity assumption moves the state forward one frame:

```
x_pred = F x            F adds each velocity to its position term
P_pred = F P F^T + Q    Q is process noise, larger when the box is larger
```

Update. When a detection z = (cx, cy, a, h) is associated to the track, the prediction is corrected:

```
S = H P_pred H^T + R           innovation covariance (R is measurement noise)
K = P_pred H^T S^-1            Kalman gain
x = x_pred + K (z - H x_pred)
P = P_pred - K S K^T
```

The gain K decides how much to trust the detection against the prediction. Noise is scaled with box height, so the filter behaves similarly for near and far objects.

When a track is not observed, only predict is applied. The state keeps moving at its last velocity, which is why a track can be re-matched after a short occlusion. The height velocity is set to zero for unobserved tracks to prevent boxes from shrinking or growing without bound.

## 4. Data association

At each frame there are T tracks (with predicted boxes) and D detections. We need a one to one matching that is as good as possible. Build a T by D cost matrix, where entry (i, j) is the cost of assigning detection j to track i. The cheapest assignment is found exactly by the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`). Pairs whose cost exceeds a threshold are rejected, so a track may stay unmatched even if a detection is left over.

The base cost is 1 minus IoU between the predicted track box and the detection box. With `fuse_score` enabled, IoU is multiplied by the detection score first, so low confidence boxes cost more.

## 5. ByteTrack: using every detection

Older trackers discarded low confidence detections as noise. ByteTrack observes that a partially occluded person often produces a low score box and is exactly the case where a track would otherwise be lost. The algorithm (`tracker.py`, `ByteTracker.update`):

1. Split detections into high score (at least `track_high_thresh`) and low score (between `track_low_thresh` and `track_high_thresh`).
2. Stage 1: match high score detections to all confirmed tracks and to recently lost tracks.
3. Stage 2: match low score detections to the tracks that stage 1 left unmatched and that were visible in the previous frame. Tracks matched here survive despite the weak detection.
4. Stage 3: tracks that are still unmatched are marked lost. Lost tracks stay in memory for `track_buffer` frames and can be matched again in stage 1.
5. High score detections that matched nothing start new tracks, if their score is at least `new_track_thresh`. A new track must be matched once more in the next frame before it counts as confirmed, which filters out one frame false positives.

ByteTrack uses motion and box overlap only. It needs no appearance model, which makes it fast, but it also means it cannot recognise an object after a long gap.

## 6. Appearance: embeddings and metric learning

A re-ID network maps a cropped image of a person to a vector (an embedding, 512 dimensions for OSNet) such that crops of the same person are close and crops of different people are far apart. The vector is scaled to unit length, so that the dot product of two vectors equals their cosine similarity: 1 means same direction, 0 means unrelated.

Training uses labelled crops with person identities. A common recipe is a classification loss over identities (softmax with label smoothing), optionally combined with a triplet loss that pushes an anchor closer to a crop of the same person than to a crop of someone else by a margin. At test time the classification layer is discarded and only the embedding is used. This is what `scripts/train_reid.py` does through torchreid.

OSNet is a compact architecture that combines convolution streams with different receptive field sizes and a gate that weights them. It is small enough for edge devices. Its smallest variant, `osnet_x0_25`, is the default.

The repository ships a colour histogram embedder as a stand in. It splits a crop into an upper and a lower half, histograms the colours of each half and takes a square root. It is cheap and needs no training, and it works in the synthetic scenario where people differ in clothing colour. It is not a substitute for a learned model.

### Appearance inside the association step

With `with_reid` enabled, the first association stage uses the BoT-SORT cost:

```
emb_cost   = cosine_distance(track_feature, detection_feature) / 2
emb_cost   = 1 when emb_cost > appearance_thresh
emb_cost   = 1 when the IoU distance exceeds proximity_thresh
cost       = min(iou_cost, emb_cost)
```

The track feature is an exponential moving average of the features seen so far, which smooths out noise from individual crops. The proximity gate prevents an appearance match between objects that are far apart in the image. This step helps when two people cross paths, and when a track has been lost for a short time. It cannot help after the track has been deleted, which is the next topic.

## 7. Identity recovery with a gallery

Once a track has been lost for longer than `track_buffer` frames, it is deleted. If the person comes back, the tracker creates a new track with a new id. To the user this looks like an identity switch. A bigger buffer is not a good fix: the Kalman prediction drifts away from the real position, so IoU is useless, and memory grows.

The identity gallery (`reid.py`) separates two concepts:

- A local track id is a short lived label from the tracker.
- A global identity is a long lived label that the user sees.

`ReIDLinker` maintains the mapping between them.

1. A new local track is observed for `confirm_frames` frames and its feature vectors are averaged.
2. The average is used as a query in the gallery. The gallery holds one unit vector per known identity, updated as an exponential moving average whenever that identity is seen. The search is exact nearest neighbour on cosine similarity (a FAISS flat inner product index, with a NumPy fallback).
3. Identities that are currently visible are excluded, and so are identities not seen for more than `max_gap_frames`. This stops two people on screen from receiving the same identity.
4. If the best remaining similarity is at least `sim_thresh`, the new local track takes the old identity. Otherwise a new identity is created.
5. Until step 4 happens the track is not reported. The result is that a recovered person produces no id switch, at the price of `confirm_frames` frames of latency for every new object. That latency shows up as a small drop in MOTA in the demo.

The threshold `sim_thresh` sets the balance between two errors. Too low, and strangers get merged into one identity. Too high, and the same person is split into several. It must be tuned on validation sequences with the real embedder, because the similarity distribution depends on the network.

## 8. Metrics

Tracking quality is more than detection quality, so there are several metrics (`metrics.py`, and TrackEval for reference numbers).

- Matching rule: in every frame a ground truth box and a predicted box can be paired if their IoU is at least 0.5.
- FN: ground truth boxes with no prediction. FP: predictions with no ground truth.
- IDSW (identity switches): a ground truth object that was matched to one predicted id and is then matched to a different predicted id.
- MOTA = 1 minus (FN + FP + IDSW) divided by the number of ground truth boxes. It is dominated by detection errors and is rather insensitive to long term identity quality.
- IDF1: first find the one to one assignment between ground truth identities and predicted identities that has the most matching frames. IDTP is the number of frames covered by that assignment. Then IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN). It measures how long, in frames, the tracker follows the correct identity.
- HOTA = square root of (DetA times AssA), averaged over IoU thresholds from 0.05 to 0.95. DetA scores detection and AssA scores association. It balances both aspects and is the standard headline metric.

Re-identification is evaluated as retrieval. For each query image, all gallery images are ranked by similarity. Gallery images with the same id from the same camera are ignored.

- Rank-k (CMC): the fraction of queries for which a correct match appears in the top k results.
- mAP: the mean over queries of the average precision of the ranked list. It also rewards finding all correct matches, not only the first.

## 9. Moving to the edge

The detector and the embedder are exported to ONNX, a portable graph format. ONNX Runtime executes it on CPU, and with the right execution provider on CUDA or TensorRT. TensorRT can build an optimised engine with FP16 or INT8 precision for NVIDIA Jetson devices. The tracker itself is a few thousand floating point operations per frame and runs on CPU. The detector and the embedder dominate latency. The embedder is called once per detection, so batching crops into a single call matters when many objects are in view.

## 10. Licence considerations

Ultralytics YOLO is released under AGPL-3.0. Using it inside a network service or a product has consequences for the source code that you must distribute. This repository keeps it optional. Alternatives are YOLOX and RT-DETR from their original open source repositories, whose licences you should confirm before use. Any detector can be plugged in as long as it returns boxes, scores and class ids in the format described in `detector.py`.

## References

- Bewley et al., Simple Online and Realtime Tracking (SORT), 2016
- Wojke et al., Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT), 2017
- Zhang et al., ByteTrack: Multi-Object Tracking by Associating Every Detection Box, ECCV 2022
- Aharon et al., BoT-SORT: Robust Associations Multi-Pedestrian Tracking, 2022
- Zhou et al., Omni-Scale Feature Learning for Person Re-Identification, ICCV 2019
- Luiten et al., HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking, IJCV 2021
- Ristani et al., Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking (IDF1), 2016
