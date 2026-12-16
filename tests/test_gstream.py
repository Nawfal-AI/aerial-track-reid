import os
import shutil
import subprocess

import numpy as np
import pytest

from aerialtrack.gstream import GstBridge, gst_available, jetson_rtsp_pipeline, polygon_arg, privacy_element, privacy_pipeline, sink_element, source_element

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN_DIR = os.path.join(ROOT, "gst", "privacyblur")
POLY = [(100, 100), (500, 100), (500, 400), (100, 400)]


def test_polygon_and_element_strings():
    assert polygon_arg([(1, 2), (3.5, 4)]) == "1.0,2.0;3.5,4.0"
    e = privacy_element(POLY, block=8)
    assert 'polygon="100.0,100.0;500.0,100.0;500.0,400.0;100.0,400.0"' in e and "block-size=8" in e and "normalized=false" in e
    n = privacy_element([(0.1, 0.1), (0.9, 0.1), (0.9, 0.9)], normalized=True)
    assert "0.1000,0.1000" in n and "normalized=true" in n
    assert privacy_element(None).startswith("privacyblur mode=outside")


def test_source_and_sink_elements_and_errors():
    assert source_element("test").startswith("videotestsrc")
    assert "rtspsrc location=rtsp://cam/stream latency=100" in source_element("rtsp://cam/stream")
    assert source_element("a.mp4") == "filesrc location=a.mp4 ! decodebin"
    assert "mp4mux" in sink_element("out.mp4") and "rtspclientsink location=rtsp://srv/x" in sink_element("rtsp://srv/x")
    assert sink_element("null").startswith("fakesink") and "autovideosink" in sink_element("display")
    with pytest.raises(ValueError):
        source_element("noextension")
    with pytest.raises(ValueError):
        sink_element("out.avi")


def test_privacy_pipeline_order_blur_before_sink():
    d = privacy_pipeline("test", "out.mp4", POLY)
    parts = d.split(" ! ")
    iblur = next(i for i, p in enumerate(parts) if p.startswith("privacyblur"))
    ienc = next(i for i, p in enumerate(parts) if p.startswith("x264enc"))
    assert iblur < ienc                       # nothing is encoded or sent before it is blurred


def test_jetson_pipeline_string_has_hardware_elements_and_blur_in_between():
    d = jetson_rtsp_pipeline("rtsp://cam/in", "rtsp://srv/out", [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9)])
    parts = d.split(" ! ")
    names = [p.split()[0] for p in parts]
    assert names.index("nvv4l2decoder") < names.index("privacyblur") < names.index("nvv4l2h264enc")


needs_gst = pytest.mark.skipif(not gst_available() or shutil.which("make") is None, reason="PyGObject, GStreamer or make missing")


@pytest.fixture(scope="module")
def plugin_env():
    r = subprocess.run(["make", "-C", PLUGIN_DIR], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("privacyblur could not be built: " + r.stderr[-200:])
    os.environ["GST_PLUGIN_PATH"] = PLUGIN_DIR


SRC = "videotestsrc num-buffers=12 pattern=checkers-1 ! video/x-raw,width=64,height=64,framerate=30/1 ! videoconvert ! video/x-raw,format=BGR"


@needs_gst
def test_bridge_delivers_blurred_frames_to_the_callback(plugin_env):
    seen = []
    desc = SRC + ' ! privacyblur polygon="16,16;48,16;48,48;16,48" block-size=8'
    n = GstBridge(desc, "fakesink", lambda f, i: (seen.append(f), None)[1]).run()
    assert n == 0 and len(seen) == 12 and seen[0].shape == (64, 64, 3)
    f = seen[0]
    assert len(np.unique(f[:8, :8].reshape(-1, 3), axis=0)) == 1          # outside: flat blocks
    assert len(np.unique(f[20:44, 20:44].reshape(-1, 3), axis=0)) > 1      # inside: untouched detail


@needs_gst
def test_bridge_round_trip_writes_a_playable_file_with_drawn_boxes(plugin_env, tmp_path):
    import cv2

    out = str(tmp_path / "o.mp4")

    def cb(frame, idx):
        cv2.rectangle(frame, (5, 5), (30, 30), (0, 0, 255), 2)
        return frame

    b = GstBridge(SRC, "videoconvert ! x264enc speed-preset=ultrafast ! h264parse ! mp4mux ! filesink location=" + out, cb)
    assert b.run() == 12 and b.frames_in == 12
    cap = cv2.VideoCapture(out)
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 12
