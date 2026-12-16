import numpy as np
import pytest

from aerialtrack.events import EventEngine
from aerialtrack.geometry3d import (
    Camera, backproject_to_ground, ground_sample_distance, locate_detection_on_ground, pose_from_yaw_pitch,
    project, projection_matrix, relative_pose_from_matches, rotation_angle_deg, triangulate_dlt,
)
from aerialtrack.privacy import (
    Geocage, PrivacyFilter, distance_to_polygon_boundary, pixelate, point_in_polygon, polygon_mask, project_polygon_to_image,
)

CAM = Camera.from_fov(1280, 720, 90.0)


def test_nadir_camera_sees_point_below_at_principal_point():
    R = pose_from_yaw_pitch(0, 90)
    t = np.array([10.0, 20.0, 30.0])
    uv, depth = project(CAM, R, t, np.array([[10.0, 20.0, 0.0]]))
    assert np.allclose(uv[0], [CAM.cx, CAM.cy], atol=1e-6) and depth[0] == pytest.approx(30.0)


def test_forward_looking_camera_axes():
    R = pose_from_yaw_pitch(0, 0)  # looking north, horizontal
    t = np.zeros(3)
    uv, _ = project(CAM, R, t, np.array([[5.0, 50.0, 0.0], [0.0, 50.0, 5.0]]))
    assert uv[0, 0] > CAM.cx and uv[1, 1] < CAM.cy  # east is right, up is up in the image
    R_e = pose_from_yaw_pitch(90, 0)                # looking east: a point to the east is centred
    uv, _ = project(CAM, R_e, t, np.array([[50.0, 0.0, 0.0]]))
    assert np.allclose(uv[0], [CAM.cx, CAM.cy], atol=1e-6)


@pytest.mark.parametrize("yaw,pitch", [(0, 90), (35, 60), (200, 45), (-70, 75)])
def test_project_backproject_roundtrip(yaw, pitch):
    R = pose_from_yaw_pitch(yaw, pitch, roll_deg=3.0)
    t = np.array([3.0, -4.0, 40.0])
    ground = np.array([[8.0, 10.0, 0.0], [-5.0, 22.0, 0.0], [12.0, 3.0, 0.0]])
    uv, depth = project(CAM, R, t, ground)
    keep = depth > 0
    back = backproject_to_ground(CAM, R, t, uv[keep])
    assert np.allclose(back, ground[keep], atol=1e-6)


def test_ray_above_horizon_does_not_hit_ground():
    R = pose_from_yaw_pitch(0, 10)
    out = backproject_to_ground(CAM, R, np.array([0, 0, 30.0]), np.array([[CAM.cx, 0.0]]))
    assert np.isnan(out).all()


def test_detection_geolocation_and_gsd():
    R = pose_from_yaw_pitch(0, 90)
    t = np.array([0.0, 0.0, 40.0])
    person_world = np.array([[6.0, -3.0, 0.0]])
    uv, _ = project(CAM, R, t, person_world)
    box = np.array([uv[0, 0] - 10, uv[0, 1] - 30, uv[0, 0] + 10, uv[0, 1]])
    est = locate_detection_on_ground(CAM, R, t, box)
    assert np.linalg.norm(est[:2] - person_world[0, :2]) < 1e-6
    assert ground_sample_distance(CAM, 40.0) == pytest.approx(40.0 / CAM.fx)


def test_two_view_triangulation_and_relative_pose():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(-20, 20, 60), rng.uniform(-20, 20, 60), rng.uniform(0, 4, 60)])
    R1, t1 = pose_from_yaw_pitch(0, 90), np.array([0.0, 0.0, 40.0])
    R2, t2 = pose_from_yaw_pitch(8, 85), np.array([6.0, 2.0, 41.0])
    uv1, _ = project(CAM, R1, t1, X)
    uv2, _ = project(CAM, R2, t2, X)
    Xh = triangulate_dlt(projection_matrix(CAM, R1, t1), projection_matrix(CAM, R2, t2), uv1, uv2)
    assert np.abs(Xh - X).max() < 1e-4
    R, t_unit, n = relative_pose_from_matches(CAM, uv1, uv2)
    R_true = R2.T @ R1  # maps view 1 camera coordinates to view 2
    # camera rotation between views: relative = R_cw2 @ R_wc1
    assert rotation_angle_deg(R @ R_true.T) < 1.0
    assert n >= 50


def test_polygon_helpers():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    assert point_in_polygon((5, 5), sq) and not point_in_polygon((15, 5), sq)
    assert distance_to_polygon_boundary((5, 5), sq) == pytest.approx(5.0)
    m = polygon_mask((20, 20), sq)
    assert m[5, 5] and not m[15, 15]


def test_geocage_rules():
    cage = Geocage(np.array([[0, 0], [100, 0], [100, 80], [0, 80]], float), max_altitude_m=50, margin_m=3)
    assert cage.contains((50, 40, 20)) and not cage.contains((50, 40, 80)) and not cage.contains((150, 40, 20))
    assert cage.margin_to_boundary((50, 40, 20)) == pytest.approx(40.0)
    assert cage.margin_to_boundary((150, 40, 20)) < 0
    assert not cage.waypoint_allowed((1, 40, 20))  # inside but closer than the margin
    assert cage.path_allowed((10, 10, 20), (90, 70, 20)) and not cage.path_allowed((10, 10, 20), (130, 10, 20))


def test_project_property_polygon_into_image():
    R, t = pose_from_yaw_pitch(0, 90), np.array([0.0, 0.0, 40.0])
    poly = project_polygon_to_image(CAM, R, t, np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], float))
    assert poly.shape == (4, 2) and (poly[:, 0].min() < CAM.cx < poly[:, 0].max())
    assert project_polygon_to_image(CAM, pose_from_yaw_pitch(0, 0), np.zeros(3), np.array([[0, -5], [5, -5], [5, -9]], float)) is None


def test_pixelate_is_irreversible_blocks_and_respects_mask():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), bool)
    mask[:, 32:] = True
    out = pixelate(img, mask, 16)
    assert np.array_equal(out[:, :32], img[:, :32])
    block = out[0:16, 32:48]
    assert block.reshape(-1, 3).std(axis=0).max() < 1.0
    assert not np.array_equal(out[:, 32:], img[:, 32:])


def test_privacy_filter_blurs_only_people_outside_property():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 255, (100, 200, 3), dtype=np.uint8)
    poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)   # property is the left half
    boxes = np.array([[20, 30, 40, 80], [140, 30, 160, 80]], float)    # one inside, one outside
    f = PrivacyFilter(poly, mode="persons_outside", block=10)
    out = f.apply(img, boxes, np.array([0, 0]))
    assert np.array_equal(out[30:80, 20:40], img[30:80, 20:40])
    assert not np.array_equal(out[30:80, 140:160], img[30:80, 140:160])
    vehicle = f.apply(img, boxes, np.array([3, 3]))
    assert np.array_equal(vehicle, img)  # vehicles are not people
    out2 = PrivacyFilter(poly, mode="outside", block=10).apply(img)
    assert np.array_equal(out2[:, :100], img[:, :100]) and not np.array_equal(out2[:, 100:], img[:, 100:])
    with pytest.raises(ValueError):
        PrivacyFilter(None, mode="outside")


def test_event_engine_zone_entry_loitering_and_stationary_vehicle():
    zone = {"yard": np.array([[100, 100], [300, 100], [300, 300], [100, 300]], float)}
    eng = EventEngine(zone, fps=10, loiter_s=2, stationary_s=3, stationary_px=5)
    kinds = []
    for f in range(1, 80):
        x = 50 + 5 * f if f < 30 else 200            # person walks, then stands in the yard
        rows = [(1, x - 10, 200, x + 10, 260, 0), (2, 400, 50, 440, 80, 3)]  # a parked car at constant position
        kinds += [(e.kind, e.gid, e.frame) for e in eng.update(f, rows)]
    names = [(k, g) for k, g, _ in kinds]
    assert ("new_identity", 1) in names and ("new_identity", 2) in names
    assert ("zone_entry", 1) in names and ("loitering", 1) in names
    assert ("vehicle_stationary", 2) in names
    assert names.count(("zone_entry", 1)) == 1 and names.count(("loitering", 1)) == 1
