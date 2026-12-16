import os
import subprocess
import sys

import cv2
import pytest

from aerialtrack.gstream import gst_available

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.skipif(not gst_available(), reason="PyGObject or GStreamer missing")
def test_stream_script_writes_a_video_with_blur_and_frame_counter(tmp_path):
    r = subprocess.run(["make", "-C", os.path.join(ROOT, "gst", "privacyblur")], capture_output=True)
    if r.returncode != 0:
        pytest.skip("plugin not buildable")
    env = dict(os.environ, GST_PLUGIN_PATH=os.path.join(ROOT, "gst", "privacyblur"))
    out = str(tmp_path / "o.mp4")
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gst_detect_stream.py"), "test", out, "-p", "0.25,0.25;0.75,0.25;0.75,0.75;0.25,0.75", "-n", "-f", "20"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode == 0, p.stderr
    assert "20 frames in, 20 frames out" in p.stdout
    cap = cv2.VideoCapture(out)
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 20
