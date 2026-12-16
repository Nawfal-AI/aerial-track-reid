import os

import numpy as np

from aerialtrack.lowlight import (
    adaptive_preprocess, appearance_robustness, auto_gamma, clahe, darken, enhance, fake_thermal,
    is_low_light, mean_brightness, normalize_thermal,
)
from aerialtrack.reid import HistogramEmbedder
from aerialtrack.sim import Scenario, SimConfig
from aerialtrack.vocyolo import convert_voc_folder, parse_voc_xml, voc_to_yolo_lines


def _img(v=128):
    rng = np.random.default_rng(0)
    return np.clip(rng.normal(v, 30, (64, 64, 3)), 0, 255).astype(np.uint8)


def test_darken_reduces_brightness_monotonically():
    img = _img(160)
    b = [mean_brightness(darken(img, g)) for g in (1.0, 0.5, 0.1, 0.02)]
    assert b[0] > b[1] > b[2] > b[3]
    assert abs(b[0] - mean_brightness(img)) < 3  # gain 1 is nearly the identity


def test_darken_is_deterministic_for_a_seed():
    img = _img()
    a = darken(img, 0.1, rng=np.random.default_rng(3))
    b = darken(img, 0.1, rng=np.random.default_rng(3))
    assert np.array_equal(a, b)


def test_auto_gamma_moves_mean_towards_target():
    dark = darken(_img(160), 0.05)
    out = auto_gamma(dark, 110.0)
    assert abs(mean_brightness(out) - 110.0) < abs(mean_brightness(dark) - 110.0)
    assert out.dtype == np.uint8 and out.shape == dark.shape


def test_clahe_and_enhance_keep_shape_and_dtype():
    img = _img()
    for m in ("none", "gamma", "clahe", "gamma_clahe"):
        o = enhance(img, m)
        assert o.shape == img.shape and o.dtype == np.uint8
    g = clahe(img[..., 0])
    assert g.ndim == 2


def test_adaptive_preprocess_only_touches_dark_frames():
    f = adaptive_preprocess(60.0)
    bright = _img(150)
    assert f(bright) is bright
    dark = darken(bright, 0.02)
    assert is_low_light(dark) and mean_brightness(f(dark)) > mean_brightness(dark)


def test_normalize_thermal_percentiles_and_invert():
    raw = np.full((32, 32), 30000, dtype=np.uint16)
    raw[:16] += np.arange(32, dtype=np.uint16)[None, :] * 10
    raw[0, 0] = 65535  # a hot pixel must not flatten the contrast
    out = normalize_thermal(raw)
    assert out.shape == (32, 32, 3) and out.dtype == np.uint8
    assert out.max() == 255 and out.min() == 0
    inv = normalize_thermal(raw, invert=True)
    assert np.array_equal(inv, 255 - out)
    flat = normalize_thermal(np.ones((8, 8)))
    assert flat.max() == 0


def test_fake_thermal_is_gray():
    t = fake_thermal(_img())
    assert t.ndim == 2


def test_appearance_cue_degrades_in_the_dark_and_enhancement_helps():
    sc = Scenario(SimConfig(seed=1))
    res = appearance_robustness(sc, HistogramEmbedder(), gains=(1.0, 0.1), methods=("none", "gamma_clahe"))
    r = {(x["gain"], x["enhancement"]): x["rank1"] for x in res}
    assert r[(1.0, "none")] > 0.9
    assert r[(0.1, "none")] < 0.5            # colour cue collapses at one tenth of the light
    assert r[(0.1, "gamma_clahe")] > r[(0.1, "none")] + 0.2


VOC = """<annotation><size><width>200</width><height>100</height><depth>3</depth></size>
<object><name>person</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>60</xmax><ymax>90</ymax></bndbox></object>
<object><name>dontcare</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>
<object><name>person</name><bndbox><xmin>150</xmin><ymin>10</ymin><xmax>260</xmax><ymax>50</ymax></bndbox></object>
</annotation>"""


def test_voc_parsing_and_yolo_lines(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text(VOC)
    w, h, boxes = parse_voc_xml(str(p))
    assert (w, h, len(boxes)) == (200, 100, 3)
    lines = voc_to_yolo_lines(w, h, boxes, {"person": 0})
    assert len(lines) == 2                    # dontcare dropped
    c, cx, cy, bw, bh = lines[0].split()
    assert c == "0" and float(cx) == 0.2 and float(cy) == 0.5 and float(bw) == 0.2 and float(bh) == 0.8
    assert float(lines[1].split()[1]) <= 1.0  # clipped to the image


def test_convert_voc_folder(tmp_path):
    xd, idr, out = tmp_path / "xml", tmp_path / "img", tmp_path / "out"
    xd.mkdir(); idr.mkdir()
    (xd / "a.xml").write_text(VOC)
    (xd / "b.xml").write_text(VOC)
    (idr / "a.jpg").write_bytes(b"x")
    stats = convert_voc_folder(str(xd), str(idr), str(out), ["person"])
    assert stats == {"images": 1, "boxes": 2, "missing_image": 1}
    assert os.path.exists(out / "labels" / "a.txt") and os.path.exists(out / "images" / "a.jpg")
