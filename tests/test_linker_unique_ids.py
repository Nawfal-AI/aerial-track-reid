"""Regression test: two tracks must never carry the same identity in the same frame.

Found on real VisDrone-MOT footage: TrackEval refused the gallery output because one identity appeared
twice in one frame. Cause: a lost local track kept its identity while a new local track was relinked to
the same identity, and then the tracker recovered the old local track.
"""
from dataclasses import dataclass

import numpy as np

from aerialtrack.config import ReIDConfig
from aerialtrack.reid import ReIDLinker


@dataclass
class FakeTrack:
    track_id: int
    curr_feat: np.ndarray
    smooth_feat: np.ndarray


def tr(tid, feat):
    f = np.asarray(feat, float)
    return FakeTrack(tid, f, f)


A = np.array([1.0, 0.0, 0.0, 0.0])
B = np.array([0.0, 1.0, 0.0, 0.0])


def make(confirm=2):
    return ReIDLinker(ReIDConfig(enabled=True, confirm_frames=confirm, sim_thresh=0.7, max_gap_frames=500), dim=4)


def test_lost_track_that_comes_back_does_not_share_the_identity_of_its_replacement():
    lk = make()
    lk.update(1, [tr(1, A)])
    out = lk.update(2, [tr(1, A)])
    gid_old = out[1]
    # local track 1 is lost, a new local track 2 with the same look is relinked to the old identity
    lk.update(3, [tr(2, A)])
    out = lk.update(4, [tr(2, A)])
    assert out[2] == gid_old
    # now the tracker recovers local track 1 while track 2 is still alive
    out = lk.update(5, [tr(1, A), tr(2, A)])
    assert list(out.values()).count(gid_old) <= 1
    assert out.get(2) == gid_old
    assert 1 not in out                       # not reported until it has earned an identity of its own
    out = lk.update(6, [tr(1, A), tr(2, A)])
    assert len(set(out.values())) == len(out)  # still unique
    assert out[1] != out[2]


def test_identity_unique_in_every_frame_under_random_track_churn():
    rng = np.random.default_rng(0)
    people = np.eye(4)
    lk = make(confirm=2)
    next_local = 1
    alive = {}
    for frame in range(1, 600):
        for lid in list(alive):
            if rng.random() < 0.08:
                del alive[lid]                       # track lost for good
        if rng.random() < 0.3 and len(alive) < 6:
            alive[next_local] = int(rng.integers(4))  # new local track, one of four lookalike people
            next_local += 1
        present = [tr(lid, people[p] + 0.05 * rng.normal(size=4)) for lid, p in alive.items() if rng.random() > 0.2]
        out = lk.update(frame, present)
        gids = list(out.values())
        assert len(gids) == len(set(gids)), f"duplicate identity in frame {frame}: {out}"


def test_pipeline_never_writes_duplicate_ids_even_if_the_linker_misbehaves():
    from aerialtrack.pipeline import run_pipeline
    from aerialtrack.config import Config, ReIDConfig, TrackerConfig
    from aerialtrack.reid import HistogramEmbedder
    from aerialtrack.sim import Scenario, SimConfig, SimDetector

    sc = Scenario(SimConfig(seed=3, frames=200))
    cfg = Config(tracker=TrackerConfig(track_buffer=20, with_reid=True), reid=ReIDConfig(enabled=True, sim_thresh=0.3, confirm_frames=2))
    rows, _ = run_pipeline(sc.frames(), SimDetector(sc), HistogramEmbedder(), cfg)
    seen = set()
    for fr, i, *_ in rows:
        assert (fr, i) not in seen
        seen.add((fr, i))
