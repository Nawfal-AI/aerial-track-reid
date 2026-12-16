import numpy as np

from aerialtrack.metrics import cmc_map, evaluate_mot


def box(x):
    return (x, 0.0, x + 10.0, 20.0)


def test_perfect_tracking():
    gt = [(f, 1, *box(f)) for f in range(1, 11)]
    m = evaluate_mot(gt, gt)
    assert m["IDF1"] == 1.0 and m["MOTA"] == 1.0 and m["IDSW"] == 0


def test_id_switch_is_counted():
    gt = [(f, 1, *box(f)) for f in range(1, 11)]
    pred = [(f, 7 if f <= 5 else 8, *box(f)) for f in range(1, 11)]
    m = evaluate_mot(gt, pred)
    assert m["IDSW"] == 1
    assert np.isclose(m["MOTA"], 1.0 - 1 / 10)
    assert np.isclose(m["IDF1"], 0.5)  # best single identity covers half of the frames


def test_missed_and_false_positive():
    gt = [(f, 1, *box(f)) for f in range(1, 5)]
    pred = [(1, 1, *box(1)), (2, 1, *box(2)), (3, 9, 500.0, 500.0, 520.0, 520.0)]
    m = evaluate_mot(gt, pred)
    assert m["FN"] == 2 + 0 and m["FP"] == 1
    assert m["recall"] == 0.5


def test_cmc_map_perfect_and_cross_camera_rule():
    qf = np.eye(3)
    gf = np.eye(3)
    ids = np.array([1, 2, 3])
    res = cmc_map(qf, ids, np.array([1, 1, 1]), gf, ids, np.array([2, 2, 2]))
    assert res["rank1"] == 1.0 and res["mAP"] == 1.0
    # same camera and same id are excluded, so there is nothing to retrieve
    res2 = cmc_map(qf, ids, np.array([1, 1, 1]), gf, ids, np.array([1, 1, 1]))
    assert res2["valid_queries"] == 0


def test_cmc_map_rank_depends_on_ordering():
    q = np.array([[1.0, 0.0]])
    g = np.array([[0.0, 1.0], [0.9, 0.1]])  # wrong item is nearest? no: second is nearest and correct
    res = cmc_map(q, np.array([5]), np.array([1]), g, np.array([4, 5]), np.array([2, 2]))
    assert res["rank1"] == 1.0
    g2 = np.array([[0.95, 0.05], [0.6, 0.4]])
    res2 = cmc_map(q, np.array([5]), np.array([1]), g2, np.array([4, 5]), np.array([2, 2]))
    assert res2["rank1"] == 0.0 and res2["rank5"] == 1.0
