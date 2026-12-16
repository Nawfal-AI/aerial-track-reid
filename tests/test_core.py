import numpy as np

from aerialtrack.boxes import cosine_distance, iou_matrix, nms, xyah_to_xyxy, xyxy_to_xyah
from aerialtrack.config import ReIDConfig, TrackerConfig, config_from_dict
from aerialtrack.kalman import KalmanFilterXYAH
from aerialtrack.tracker import ByteTracker


def test_box_roundtrip():
    b = np.array([10.0, 20.0, 50.0, 100.0])
    assert np.allclose(xyah_to_xyxy(xyxy_to_xyah(b)), b)


def test_iou_known_values():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    iou = iou_matrix(a, b)[0]
    assert np.isclose(iou[0], 1.0)
    assert np.isclose(iou[1], 50.0 / 150.0)
    assert iou[2] == 0.0


def test_cosine_distance_identical_and_orthogonal():
    d = cosine_distance(np.array([[1.0, 0.0]]), np.array([[2.0, 0.0], [0.0, 3.0]]))
    assert np.allclose(d, [[0.0, 1.0]])


def test_nms_keeps_best_of_overlaps():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert sorted(keep.tolist()) == [0, 2]


def test_kalman_tracks_constant_velocity():
    kf = KalmanFilterXYAH()
    mean, cov = kf.initiate(xyxy_to_xyah(np.array([0.0, 0.0, 20.0, 40.0])))
    for t in range(1, 30):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, xyxy_to_xyah(np.array([2.0 * t, 0.0, 20.0 + 2.0 * t, 40.0])))
    assert abs(mean[4] - 2.0) < 0.3  # learned x velocity


def test_tracker_keeps_ids_for_two_objects():
    tr = ByteTracker(TrackerConfig())
    seen = set()
    for f in range(20):
        dets = np.array([[10 + 3 * f, 10, 40 + 3 * f, 70, 0.9], [200, 100, 230, 160, 0.8]])
        out = tr.update(dets)
        assert len(out) == 2
        seen.update(t.track_id for t in out)
    assert seen == {1, 2}


def test_tracker_recovers_after_short_gap():
    tr = ByteTracker(TrackerConfig(track_buffer=30))
    ids = []
    for f in range(40):
        dets = np.zeros((0, 5)) if 15 <= f < 20 else np.array([[100 + 2 * f, 50, 130 + 2 * f, 110, 0.9]])
        out = tr.update(dets)
        ids.extend(t.track_id for t in out)
    assert set(ids) == {1}


def test_tracker_new_id_after_long_gap():
    tr = ByteTracker(TrackerConfig(track_buffer=10))
    ids = []
    for f in range(60):
        dets = np.zeros((0, 5)) if 15 <= f < 40 else np.array([[100, 50, 130, 110, 0.9]])
        ids.extend(t.track_id for t in tr.update(dets))
    assert len(set(ids)) == 2


def test_low_score_detection_keeps_track_alive():
    tr = ByteTracker(TrackerConfig())
    ids = []
    for f in range(20):
        score = 0.3 if 8 <= f < 12 else 0.9  # low score but above the low threshold
        ids.extend(t.track_id for t in tr.update(np.array([[100, 50, 130, 110, score]])))
    assert set(ids) == {1}


def test_config_rejects_unknown_keys():
    import pytest

    with pytest.raises(ValueError):
        config_from_dict({"tracker": {"not_a_key": 1}})
    cfg = config_from_dict({"reid": {"enabled": True}})
    assert isinstance(cfg.reid, ReIDConfig) and cfg.reid.enabled
