import os

import numpy as np

from aerialtrack.data import iter_frames
from aerialtrack.sim import Scenario, SimConfig
from aerialtrack.viz import render_video


def test_frame_folder_and_video_roundtrip(tmp_path):
    import cv2

    s = Scenario(SimConfig(frames=12, seed=3))
    folder = tmp_path / "seq"
    folder.mkdir()
    for i, frame in enumerate(s.frames(), start=1):
        cv2.imwrite(str(folder / f"{i:07d}.jpg"), frame)
    frames = list(iter_frames(str(folder)))
    assert len(frames) == 12 and frames[0].shape == (480, 640, 3)
    out = str(tmp_path / "out.mp4")
    rows = [(1, 1, 10.0, 10.0, 50.0, 90.0, 0.9, 0)]
    render_video(iter_frames(str(folder)), rows, out)
    assert os.path.getsize(out) > 0
