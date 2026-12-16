# Integrating the models and the tracker into a C++ inference node

Status: described here, not implemented in this repository. Everything below is a plan with the interfaces fixed, so that the Python reference implementation can act as the specification and as the test oracle for a C++ port.

## What crosses the Python and C++ boundary

Detector (ONNX, exported by `scripts/export_onnx.py detector`)

- Input: float32 tensor (1, 3, S, S), RGB, values in 0 to 1, letterboxed with grey value 114. S is the export size, 1280 by default.
- Output: float32 tensor (1, 4 + C, N) with box centre x, centre y, width and height in letterboxed pixels, then C class scores. C is 10 for the VisDrone classes.
- Post processing to port: threshold on the best class score, class aware NMS, undo the letterbox. The reference is `decode_yolov8` in `aerialtrack/detector.py`.

Re-identification network (ONNX, exported by `scripts/export_onnx.py reid`)

- Input: float32 tensor (N, 3, 256, 128), RGB, divided by 255, then normalised with mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225). The batch dimension is dynamic.
- Output: float32 tensor (N, D) of features. Normalise each row to unit length after inference.
- Crop rule: take the detection box, clip it to the image, resize the crop to 128 by 256 pixels with bilinear interpolation. The reference is `OnnxReIDEmbedder` in `aerialtrack/reid.py`.

Tracker and gallery

- State per track: Kalman mean (8 values) and covariance (8 by 8), score, class, smoothed feature, frame counters.
- Operations per frame: predict all tracks, build cost matrices, solve the assignment problem, update matched tracks, create and delete tracks. Matrices are at most a few hundred rows and columns, so a plain Hungarian implementation is fast enough.
- Gallery: one unit vector per identity, searched by dot product. A brute force loop is enough for hundreds of identities. FAISS is optional.

## Two integration options

Option A, keep the tracker in Python. The C++ node runs the detector and embedder and publishes detections with features (a ROS 2 message holding boxes, scores, classes and a feature array). A Python node subscribes, runs `ByteTracker` and `ReIDLinker`, and publishes tracked objects. Fastest to build, and good enough for a prototype. The cost is serialisation overhead and a Python process on the device.

Option B, port the tracker to C++. Port `kalman.py`, `tracker.py` and the gallery part of `reid.py` into a library with Eigen for the matrices and a small Hungarian solver. The official ByteTrack repository contains a C++ implementation of the Kalman filter and tracker that can be used as a reference. Check its licence before copying anything. Keep the Python code as the oracle.

## How to prove that the port is correct

1. Dump intermediate data from Python: detections per frame, features per frame, and the output rows of `run_pipeline` for a test sequence.
2. Feed the same detections and features to the C++ tracker. The track ids and boxes must match the Python output to within floating point tolerance. This tests the tracker in isolation.
3. Feed the same frames to the C++ detector and embedder and compare against the Python ONNX Runtime output: box coordinates within 0.5 pixel and feature cosine similarity above 0.999. This tests preprocessing and decoding.
4. Run the full node on the sequence and compare the MOTChallenge file with the Python one using `scripts/prepare_trackeval.py` and `scripts/run_trackeval.py`.

## Performance work after correctness

- Run the detector with the CUDA or TensorRT execution provider on a Jetson. Build FP16 first, then INT8 with a calibration set drawn from the training distribution, and report the accuracy loss next to the speed gain.
- Do letterbox and normalisation on the GPU, for example with a small CUDA kernel, to avoid a CPU round trip.
- Batch all crops of one frame into a single embedder call.
- Measure and report end to end latency per stage (decode, preprocess, detect, embed, track) on the real device, with power draw where the platform exposes it.
