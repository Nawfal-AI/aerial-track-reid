import os

import cv2
import numpy as np
import pytest

from aerialtrack.segmentation import (
    box_to_mask, compare_masks, convert_labels_folder, foot_point, grabcut_mask, mask_iou, mask_to_polygon,
    masked_crop, parse_yolo_seg_line, polygon_to_mask, yolo_det_to_seg, yolo_seg_line,
)

H, W = 240, 320


def _scene(seed=0, noise=6.0):
    rng = np.random.default_rng(seed)
    img = rng.integers(90, 130, (H, W, 3)).astype(np.float64)
    gt = np.zeros((H, W), np.uint8)
    cv2.ellipse(gt, (160, 120), (30, 60), 0, 0, 360, 1, -1)
    img[gt > 0] = (40, 70, 200)
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), gt.astype(bool)


BOX = (125, 55, 195, 185)


def test_mask_iou_basics():
    a = np.zeros((10, 10), bool); a[:5] = True
    b = np.zeros((10, 10), bool); b[:, :5] = True
    assert mask_iou(a, a) == 1.0
    assert mask_iou(a, b) == pytest.approx(25 / 75)
    assert mask_iou(np.zeros((4, 4), bool), np.zeros((4, 4), bool)) == 1.0


def test_grabcut_beats_the_box_baseline_on_a_noisy_ellipse():
    img, gt = _scene()
    m = grabcut_mask(img, BOX)
    assert mask_iou(m, gt) > 0.85
    assert mask_iou(m, gt) > mask_iou(box_to_mask((H, W), BOX), gt) + 0.15
    assert m[:55].sum() == 0 and m[:, :125].sum() == 0   # never leaves the box


def test_grabcut_tiny_box_falls_back_to_box():
    img, _ = _scene()
    m = grabcut_mask(img, (10, 10, 13, 13))
    assert m.sum() == 9


def test_grabcut_box_partly_outside_image():
    img, _ = _scene()
    m = grabcut_mask(img, (-20, -20, 40, 40))
    assert m.shape == (H, W) and m.sum() > 0


def test_compare_masks_summary():
    img, gt = _scene()
    r = compare_masks([grabcut_mask(img, BOX), box_to_mask((H, W), BOX)], [gt, gt])
    assert r["n"] == 2 and 0.5 < r["mean_iou"] < 1.0 and r["frac_iou_ge_0.5"] == 1.0
    with pytest.raises(ValueError):
        compare_masks([], [])


def test_polygon_roundtrip_keeps_shape():
    _, gt = _scene()
    poly = mask_to_polygon(gt)
    assert poly is not None and len(poly) >= 3
    assert mask_iou(polygon_to_mask((H, W), poly), gt) > 0.95
    assert mask_to_polygon(np.zeros((5, 5), bool)) is None


def test_yolo_seg_line_roundtrip():
    poly = np.array([[10, 20], [110, 20], [110, 70]], float)
    line = yolo_seg_line(3, poly, 200, 100)
    c, back = parse_yolo_seg_line(line, 200, 100)
    assert c == 3 and np.allclose(back, poly, atol=1e-3)
    out = yolo_seg_line(0, np.array([[-5, -5], [500, 0], [0, 500]], float), 100, 100)
    assert all(0.0 <= float(v) <= 1.0 for v in out.split()[1:])


def test_det_labels_to_seg_labels_and_folder(tmp_path):
    img, gt = _scene()
    cx, cy, bw, bh = (160 / W), (120 / H), (70 / W), (130 / H)
    lines = yolo_det_to_seg(img, [f"0 {cx} {cy} {bw} {bh}", "bad line"])
    assert len(lines) == 1 and lines[0].startswith("0 ")
    _, pts = parse_yolo_seg_line(lines[0], W, H)
    assert mask_iou(polygon_to_mask((H, W), pts), gt) > 0.8

    imgs, labs, out = tmp_path / "i", tmp_path / "l", tmp_path / "o"
    imgs.mkdir(); labs.mkdir()
    cv2.imwrite(str(imgs / "a.jpg"), img)
    cv2.imwrite(str(imgs / "nolabel.jpg"), img)
    (labs / "a.txt").write_text(f"0 {cx} {cy} {bw} {bh}\n")
    stats = convert_labels_folder(str(imgs), str(labs), str(out))
    assert stats == {"images": 1, "objects": 1, "skipped": 1}
    assert os.path.exists(out / "a.txt")


def test_masked_crop_and_foot_point():
    img, gt = _scene()
    crop = masked_crop(img, gt, BOX)
    assert crop.shape == (130, 70, 3) and (crop == 0).all(axis=2).any()
    x, y = foot_point(gt)
    assert 175 <= y <= 180 and abs(x - 160) < 5
    assert foot_point(np.zeros((4, 4), bool)) is None
