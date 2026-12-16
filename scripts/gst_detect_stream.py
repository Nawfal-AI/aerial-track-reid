"""Detector, tracker and privacy blur on a live or recorded stream through GStreamer.

Usage:
    python scripts/gst_detect_stream.py SOURCE SINK [-c CONFIG.yaml] [-p "x,y;x,y;..."] [-n] [-f N]

    SOURCE   test | rtsp://host/path | video file
    SINK     null | display | rtsp://host/path (needs an RTSP server such as MediaMTX) | out.mp4
    -c       a YAML file as for `python -m aerialtrack track`. Without it only the blur and a frame counter run.

Order of operations per frame: decode, blur (privacyblur element, so the Python side already sees blurred
pixels), detect, track, draw, encode. Build the element first: make -C gst/privacyblur, then
export GST_PLUGIN_PATH=$PWD/gst/privacyblur. Needs PyGObject (python3-gi).

Tested here: source test or a file, sink null or out.mp4, no config (see tests/test_gstream.py and
tests/test_gst_script.py). NOT tested: RTSP in or out, display, a real detector config, Jetson, macOS.
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aerialtrack.gstream import GstBridge, privacy_element, sink_element, source_element  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("sink")
    ap.add_argument("-c", "--config", help="YAML config as for the track command")
    ap.add_argument("-p", "--polygon", help="x,y;x,y;... property polygon for the blur")
    ap.add_argument("-n", "--normalized", action="store_true", help="polygon coordinates are fractions of the frame size")
    ap.add_argument("-f", "--frames", type=int, help="stop after this many frames")
    a = ap.parse_args(argv)

    poly = [tuple(float(v) for v in p.split(",")) for p in a.polygon.split(";")] if a.polygon else None
    if a.source == "test" and a.frames:
        src = f"videotestsrc num-buffers={a.frames} pattern=ball ! video/x-raw,width=640,height=480,framerate=30/1"
    else:
        src = source_element(a.source)
    desc = " ! ".join([src, "videoconvert", "video/x-raw,format=BGR", privacy_element(poly, a.normalized)])

    state = {"n": 0}
    detector = embedder = tracker = None
    if a.config:
        from aerialtrack.config import load_config
        from aerialtrack.detector import build_detector
        from aerialtrack.reid import build_embedder
        from aerialtrack.tracker import ByteTracker

        cfg = load_config(a.config)
        detector = build_detector(cfg.detector)
        embedder = build_embedder(cfg.embedder) if cfg.tracker.with_reid else None
        tracker = ByteTracker(cfg.tracker)
        keep = set(cfg.classes)

    import numpy as np

    def on_frame(frame, idx):
        state["n"] += 1
        if detector is not None:
            dets = np.asarray(detector.detect(frame, idx), dtype=np.float64).reshape(-1, 6)
            if keep and len(dets):
                dets = dets[[int(c) in keep for c in dets[:, 5]]]
            feats = embedder.embed(frame, dets[:, :4]) if (embedder is not None and len(dets)) else (np.zeros((0, embedder.dim)) if embedder is not None else None)
            for t in tracker.update(dets[:, :5], feats, dets[:, 5]):
                x1, y1, x2, y2 = [int(v) for v in t.xyxy]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, str(t.track_id), (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(frame, f"frame {idx}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return frame

    out = GstBridge(desc, sink_element(a.sink), on_frame)
    n = out.run(max_frames=a.frames)
    print(f"{state['n']} frames in, {n} frames out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
