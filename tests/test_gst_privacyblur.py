"""Pixel level test of the privacyblur GStreamer element.

Skipped automatically when GStreamer or a C compiler is not installed. The element is built on demand
with make. A deterministic checkerboard source is used, so the pixel output can be compared with a
reference run that does not contain the element.
"""
import os
import shutil
import subprocess

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN_DIR = os.path.join(ROOT, "gst", "privacyblur")
W = H = 64

pytestmark = pytest.mark.skipif(
    shutil.which("gst-launch-1.0") is None or shutil.which("pkg-config") is None or shutil.which("make") is None,
    reason="GStreamer, pkg-config or make not installed",
)


@pytest.fixture(scope="module")
def env():
    r = subprocess.run(["make", "-C", PLUGIN_DIR], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("privacyblur could not be built here: " + r.stderr[-300:])
    e = dict(os.environ)
    e["GST_PLUGIN_PATH"] = PLUGIN_DIR
    return e


def is_flat(block: np.ndarray) -> bool:
    """True when every pixel of the block has the same value (one flat colour)."""
    return len(np.unique(block.reshape(-1, block.shape[-1]), axis=0)) == 1


def run_pipeline(env, tmp_path, element: str, fmt: str = "RGB", name: str = "out.raw") -> np.ndarray:
    out = str(tmp_path / name)
    caps = f"video/x-raw,format={fmt},width={W},height={H},framerate=10/1"
    desc = f"videotestsrc num-buffers=1 pattern=checkers-1 ! {caps} ! {element}filesink location={out}"
    r = subprocess.run(["gst-launch-1.0", "-q"] + desc.split(), capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    ch = {"RGB": 3, "BGR": 3, "RGBA": 4, "GRAY8": 1}[fmt]
    return np.fromfile(out, dtype=np.uint8).reshape(H, W, ch)


def test_inside_identical_outside_pixelated(env, tmp_path):
    ref = run_pipeline(env, tmp_path, "", name="ref.raw")
    poly = "16,16;48,16;48,48;16,48"
    got = run_pipeline(env, tmp_path, f'privacyblur polygon="{poly}" block-size=8 ! ', name="blur.raw")
    inner = (slice(18, 46), slice(18, 46))
    assert np.array_equal(got[inner], ref[inner])
    outer = got[:8, :8]
    assert not np.array_equal(outer, ref[:8, :8])
    assert is_flat(outer) and not is_flat(ref[:8, :8])  # one flat colour per block, source has detail


def test_inside_mode_blurs_the_polygon(env, tmp_path):
    ref = run_pipeline(env, tmp_path, "", name="ref2.raw")
    poly = "16,16;48,16;48,48;16,48"
    got = run_pipeline(env, tmp_path, f'privacyblur polygon="{poly}" mode=inside block-size=8 ! ', name="in.raw")
    assert np.array_equal(got[:8, :8], ref[:8, :8])
    assert is_flat(got[24:32, 24:32])


def test_normalized_polygon_and_disable(env, tmp_path):
    ref = run_pipeline(env, tmp_path, "", name="ref3.raw")
    poly = "0.25,0.25;0.75,0.25;0.75,0.75;0.25,0.75"
    got = run_pipeline(env, tmp_path, f'privacyblur polygon="{poly}" normalized=true block-size=8 ! ', name="n.raw")
    assert np.array_equal(got[20:44, 20:44], ref[20:44, 20:44]) and is_flat(got[:8, :8])
    off = run_pipeline(env, tmp_path, f'privacyblur polygon="{poly}" enabled=false ! ', name="off.raw")
    assert np.array_equal(off, ref)


def test_other_pixel_formats(env, tmp_path):
    for fmt in ("RGBA", "GRAY8"):
        ref = run_pipeline(env, tmp_path, "", fmt=fmt, name=f"r_{fmt}.raw")
        got = run_pipeline(env, tmp_path, 'privacyblur polygon="16,16;48,16;48,48;16,48" block-size=8 ! ', fmt=fmt, name=f"b_{fmt}.raw")
        assert np.array_equal(got[20:44, 20:44], ref[20:44, 20:44])
        assert is_flat(got[:8, :8])


def test_no_polygon_passes_through(env, tmp_path):
    ref = run_pipeline(env, tmp_path, "", name="ref4.raw")
    got = run_pipeline(env, tmp_path, "privacyblur ! ", name="pass.raw")
    assert np.array_equal(got, ref)
