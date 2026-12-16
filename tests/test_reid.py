import numpy as np

from aerialtrack.config import ReIDConfig
from aerialtrack.reid import HistogramEmbedder, IdentityGallery, ReIDLinker


def test_histogram_embedder_separates_colours():
    emb = HistogramEmbedder()
    img = np.full((100, 200, 3), 110, dtype=np.uint8)
    img[10:60, 10:40, :] = (200, 30, 30)
    img[10:60, 100:130, :] = (30, 30, 200)
    f = emb.embed(img, np.array([[10, 10, 40, 60], [10, 10, 40, 60], [100, 10, 130, 60]], dtype=float))
    assert np.isclose(f[0] @ f[1], 1.0)
    assert f[0] @ f[2] < 0.5
    assert np.allclose(np.linalg.norm(f, axis=1), 1.0)


def test_gallery_search_respects_exclusion_and_age():
    for use_faiss in (False, True):
        g = IdentityGallery(2, use_faiss=use_faiss)
        g.update(1, np.array([1.0, 0.0]), frame_id=10)
        g.update(2, np.array([0.0, 1.0]), frame_id=100)
        hits = g.search(np.array([1.0, 0.1]), exclude=set(), frame_id=120, max_gap=500)
        assert hits[0].gid == 1
        assert [h.gid for h in g.search(np.array([1.0, 0.1]), exclude={1}, frame_id=120, max_gap=500)] == [2]
        assert [h.gid for h in g.search(np.array([1.0, 0.1]), exclude=set(), frame_id=120, max_gap=50)] == [2]


class FakeTrack:
    def __init__(self, tid, feat):
        self.track_id = tid
        f = np.asarray(feat, dtype=float)
        self.curr_feat = self.smooth_feat = f / np.linalg.norm(f)


def test_linker_recovers_identity_and_delays_new_tracks():
    linker = ReIDLinker(ReIDConfig(enabled=True, confirm_frames=3, sim_thresh=0.9), dim=2)
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    out = {}
    for fr in range(1, 4):  # track 1 appears; reported only from its third observation
        out = linker.update(fr, [FakeTrack(1, a)])
        assert (1 in out) == (fr >= 3)
    first = out[1]
    for fr in range(4, 8):  # another person
        linker.update(fr, [FakeTrack(1, a), FakeTrack(2, b)])
    for fr in range(8, 12):  # track 1 vanishes, track 3 with the same appearance appears
        out = linker.update(fr, [FakeTrack(2, b), FakeTrack(3, a)])
    assert out[3] == first
    assert out[2] != first
    assert len(linker.relinks) == 1
