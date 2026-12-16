import os

import numpy as np

from aerialtrack.data import load_reid_folder, load_visdrone_mot_gt
from aerialtrack.detector import decode_yolov8


def test_decode_yolov8_maps_back_to_image_coordinates():
    # one confident box centred at (320, 320) size 100x200 in the 640x640 letterboxed input
    nc = 3
    out = np.zeros((1, 4 + nc, 4), dtype=np.float32)
    out[0, :4, 0] = [320, 320, 100, 200]
    out[0, 4 + 1, 0] = 0.9
    out[0, :4, 1] = [322, 322, 100, 200]  # near duplicate to be suppressed
    out[0, 4 + 1, 1] = 0.6
    out[0, :4, 2] = [100, 100, 20, 20]
    out[0, 4 + 2, 2] = 0.05  # below threshold
    # original image 1280x720 -> ratio 0.5, vertical padding (640 - 360) / 2 = 140
    res = decode_yolov8(out, ratio=0.5, pad=(0.0, 140.0), conf=0.25, iou=0.5, shape=(720, 1280))
    assert res.shape == (1, 6)
    x1, y1, x2, y2, score, cls = res[0]
    assert np.allclose([x1, x2], [540, 740]) and np.allclose([y1, y2], [(220 - 140) * 2, (420 - 140) * 2])
    assert cls == 1 and np.isclose(score, 0.9)


def test_visdrone_gt_loader_filters(tmp_path):
    p = os.path.join(tmp_path, "seq.txt")
    with open(p, "w") as f:
        f.write("1,5,10,20,30,60,1,1,0,0\n")   # pedestrian kept
        f.write("1,6,10,20,30,60,0,1,0,0\n")   # score 0 ignored
        f.write("1,7,10,20,30,60,1,4,0,0\n")   # car dropped for person group
    rows = load_visdrone_mot_gt(p)
    assert rows == [(1, 5, 10.0, 20.0, 40.0, 80.0)]


def test_reid_folder_parser(tmp_path):
    for n in ["0007_c2s1_000451_00.jpg", "-1_c1s1_000001_00.jpg", "0009_c3s2_000010_01.png", "notes.txt"]:
        open(os.path.join(tmp_path, n), "w").close()
    paths, pids, cams = load_reid_folder(str(tmp_path))
    assert pids.tolist() == [7, 9] and cams.tolist() == [2, 3] and len(paths) == 2


def test_convert_identity_folders(tmp_path):
    import subprocess
    import sys

    src = tmp_path / "src"
    for ident in ("a", "b", "c", "d"):
        (src / ident).mkdir(parents=True)
        for k in range(4):
            (src / ident / f"{k}.jpg").write_bytes(b"x")
    out = tmp_path / "out"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, os.path.join(root, "scripts", "convert_identity_folders.py"), str(src), str(out)], check=True, capture_output=True)
    _, tp, _ = load_reid_folder(str(out / "train"))
    _, qp, qc = load_reid_folder(str(out / "query"))
    _, gp, gc = load_reid_folder(str(out / "gallery"))
    assert len(tp) == 8 and len(qp) == 4 and len(gp) == 4
    assert set(qc) == {1} and set(gc) == {2}
    assert set(tp).isdisjoint(set(qp))
