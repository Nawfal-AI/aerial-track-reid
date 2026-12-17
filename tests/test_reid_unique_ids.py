"""A local track that reappears must not share an identity another track has since taken over."""
from types import SimpleNamespace

import numpy as np

from aerialtrack.config import ReIDConfig
from aerialtrack.reid import ReIDLinker


def _track(tid):
    feat = np.r_[1.0, np.zeros(7)]
    return SimpleNamespace(track_id=tid, curr_feat=feat, smooth_feat=feat)


def test_reappearing_track_does_not_duplicate_an_identity():
    linker = ReIDLinker(ReIDConfig(confirm_frames=1, sim_thresh=0.75, use_faiss=False), dim=8)
    first = linker.update(1, [_track(10)])[10]
    assert linker.update(2, [_track(20)])[20] == first  # track 10 is lost, track 20 recovers it
    out = linker.update(3, [_track(10), _track(20)])  # track 10 comes back
    assert len(set(out.values())) == len(out) == 2
    assert out[20] == first
