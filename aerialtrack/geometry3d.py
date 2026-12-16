"""3D vision building blocks for a downward or oblique looking drone camera.

World frame: ENU, x east, y north, z up, in metres. Camera frame: x right, y down, z forward.
Pose: R_wc maps camera vectors to world vectors, t is the camera centre in the world.
Everything here is a pinhole model with no lens distortion. Undistort frames first if the lens needs it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @staticmethod
    def from_fov(width: int, height: int, hfov_deg: float) -> "Camera":
        f = (width / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
        return Camera(f, f, width / 2.0, height / 2.0)


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


# camera looking north, horizontal: cam x -> east, cam y (down) -> -z, cam z (forward) -> north
_R0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def pose_from_yaw_pitch(yaw_deg: float, pitch_down_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Yaw is the compass heading (0 north, 90 east). Pitch is the angle below the horizon (90 = straight down)."""
    yaw, pitch, roll = np.deg2rad([yaw_deg, pitch_down_deg, roll_deg])
    ry = np.array([[np.cos(roll), -np.sin(roll), 0.0], [np.sin(roll), np.cos(roll), 0.0], [0.0, 0.0, 1.0]])
    return _rz(-yaw) @ _R0 @ _rx(-pitch) @ ry


def project(cam: Camera, R_wc: np.ndarray, t: np.ndarray, Xw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """World points (N, 3) to pixels (N, 2) and camera depth (N,). Depth <= 0 means behind the camera."""
    Xw = np.asarray(Xw, dtype=np.float64).reshape(-1, 3)
    Xc = (R_wc.T @ (Xw - np.asarray(t, dtype=np.float64)).T).T
    z = Xc[:, 2]
    safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = cam.fx * Xc[:, 0] / safe + cam.cx
    v = cam.fy * Xc[:, 1] / safe + cam.cy
    return np.stack([u, v], axis=1), z


def backproject_to_ground(cam: Camera, R_wc: np.ndarray, t: np.ndarray, uv: np.ndarray, ground_z: float = 0.0) -> np.ndarray:
    """Intersect pixel rays with the plane z = ground_z. Returns (N, 3), NaN where the ray does not hit the plane ahead."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    t = np.asarray(t, dtype=np.float64)
    rays_c = np.stack([(uv[:, 0] - cam.cx) / cam.fx, (uv[:, 1] - cam.cy) / cam.fy, np.ones(len(uv))], axis=1)
    rays_w = (R_wc @ rays_c.T).T
    out = np.full((len(uv), 3), np.nan)
    dz = rays_w[:, 2]
    ok = np.abs(dz) > 1e-9
    s = np.where(ok, (ground_z - t[2]) / np.where(ok, dz, 1.0), -1.0)
    hit = ok & (s > 0)
    out[hit] = t + rays_w[hit] * s[hit, None]
    return out


def locate_detection_on_ground(cam: Camera, R_wc: np.ndarray, t: np.ndarray, box_xyxy: np.ndarray, ground_z: float = 0.0) -> np.ndarray:
    """World position of a standing object from its box: the bottom centre is taken as the foot point.
    Assumes flat ground. The error grows with terrain slope, pose error and distance from nadir."""
    x1, y1, x2, y2 = box_xyxy[:4]
    return backproject_to_ground(cam, R_wc, t, np.array([[(x1 + x2) / 2.0, y2]]), ground_z)[0]


def ground_sample_distance(cam: Camera, altitude_m: float) -> float:
    """Metres on the ground per pixel at nadir."""
    return altitude_m / cam.fx


def triangulate_dlt(P1: np.ndarray, P2: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Linear triangulation of matched pixels x1, x2 (N, 2) with 3x4 projection matrices. Returns (N, 3)."""
    out = []
    for a, b in zip(np.asarray(x1, float), np.asarray(x2, float)):
        A = np.stack([a[0] * P1[2] - P1[0], a[1] * P1[2] - P1[1], b[0] * P2[2] - P2[0], b[1] * P2[2] - P2[1]])
        _, _, vt = np.linalg.svd(A)
        X = vt[-1]
        out.append(X[:3] / X[3])
    return np.array(out)


def projection_matrix(cam: Camera, R_wc: np.ndarray, t: np.ndarray) -> np.ndarray:
    R_cw = R_wc.T
    return cam.K @ np.hstack([R_cw, (-R_cw @ np.asarray(t, float)).reshape(3, 1)])


def relative_pose_from_matches(cam: Camera, pts1: np.ndarray, pts2: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Essential matrix pose between two views. Returns (R, t_unit, inliers) mapping view 1 coordinates to view 2.
    The translation has unit length: monocular geometry cannot recover metric scale without extra information
    such as altitude, GPS or an IMU."""
    import cv2

    p1 = np.ascontiguousarray(pts1, dtype=np.float64)
    p2 = np.ascontiguousarray(pts2, dtype=np.float64)
    E, mask = cv2.findEssentialMat(p1, p2, cam.K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    n, R, t, _ = cv2.recoverPose(E, p1, p2, cam.K, mask=mask)
    return R, t.ravel(), int(n)


def rotation_angle_deg(R: np.ndarray) -> float:
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
