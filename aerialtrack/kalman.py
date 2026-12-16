"""Constant velocity Kalman filter over the box state (cx, cy, aspect, height)."""
from __future__ import annotations

import numpy as np
import scipy.linalg


class KalmanFilterXYAH:
    """State is 8 dimensional: (cx, cy, a, h, vcx, vcy, va, vh).

    Noise is scaled by the current box height, which makes the filter behave
    consistently for the small, far away objects typical of aerial footage.
    """

    def __init__(self) -> None:
        dt = 1.0
        self._motion_mat = np.eye(8)
        for i in range(4):
            self._motion_mat[i, 4 + i] = dt
        self._update_mat = np.eye(4, 8)
        self._std_pos = 1.0 / 20
        self._std_vel = 1.0 / 160

    def initiate(self, measurement: np.ndarray):
        mean = np.r_[measurement, np.zeros(4)]
        h = measurement[3]
        std = [
            2 * self._std_pos * h,
            2 * self._std_pos * h,
            1e-2,
            2 * self._std_pos * h,
            10 * self._std_vel * h,
            10 * self._std_vel * h,
            1e-5,
            10 * self._std_vel * h,
        ]
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray):
        h = mean[3]
        std_pos = [self._std_pos * h, self._std_pos * h, 1e-2, self._std_pos * h]
        std_vel = [self._std_vel * h, self._std_vel * h, 1e-5, self._std_vel * h]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = self._motion_mat @ mean
        cov = self._motion_mat @ cov @ self._motion_mat.T + motion_cov
        return mean, cov

    def project(self, mean: np.ndarray, cov: np.ndarray):
        h = mean[3]
        std = [self._std_pos * h, self._std_pos * h, 1e-1, self._std_pos * h]
        innovation_cov = np.diag(np.square(std))
        mean = self._update_mat @ mean
        cov = self._update_mat @ cov @ self._update_mat.T + innovation_cov
        return mean, cov

    def update(self, mean: np.ndarray, cov: np.ndarray, measurement: np.ndarray):
        pmean, pcov = self.project(mean, cov)
        chol, lower = scipy.linalg.cho_factor(pcov, lower=True, check_finite=False)
        gain = scipy.linalg.cho_solve(
            (chol, lower), (cov @ self._update_mat.T).T, check_finite=False
        ).T
        innovation = measurement - pmean
        new_mean = mean + innovation @ gain.T
        new_cov = cov - gain @ pcov @ gain.T
        return new_mean, new_cov
