"""Kalman filter for bounding boxes in (cx, cy, w, h) space with constant-velocity motion.

Process/measurement noise scale with box size (as in DeepSORT / ByteTrack / BoT-SORT) so the same filter
behaves sensibly for tiny distant objects and large close-up ones.
"""
from __future__ import annotations

import numpy as np

# 0.95 quantile of the chi-square distribution (used for Mahalanobis gating), indexed by DoF
CHI2INV95 = {1: 3.8415, 2: 5.9915, 3: 7.8147, 4: 9.4877, 5: 11.070, 6: 12.592, 7: 14.067, 8: 15.507}


def xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    box = np.asarray(box, dtype=np.float64)
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]])


def cxcywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    return np.array([b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2])


class KalmanBoxFilter:
    ndim = 4

    def __init__(self, std_weight_position: float = 1.0 / 20, std_weight_velocity: float = 1.0 / 160) -> None:
        self._F = np.eye(8)
        for i in range(4):
            self._F[i, 4 + i] = 1.0
        self._H = np.eye(4, 8)
        self.swp = std_weight_position
        self.swv = std_weight_velocity

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.r_[measurement, np.zeros(4)]
        w, h = max(measurement[2], 1.0), max(measurement[3], 1.0)
        std = [2 * self.swp * w, 2 * self.swp * h, 2 * self.swp * w, 2 * self.swp * h,
               10 * self.swv * w, 10 * self.swv * h, 10 * self.swv * w, 10 * self.swv * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, h = max(mean[2], 1.0), max(mean[3], 1.0)
        std = [self.swp * w, self.swp * h, self.swp * w, self.swp * h,
               self.swv * w, self.swv * h, self.swv * w, self.swv * h]
        Q = np.diag(np.square(std))
        mean = self._F @ mean
        cov = self._F @ cov @ self._F.T + Q
        return mean, cov

    def project(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, h = max(mean[2], 1.0), max(mean[3], 1.0)
        R = np.diag(np.square([self.swp * w, self.swp * h, self.swp * w, self.swp * h]))
        return self._H @ mean, self._H @ cov @ self._H.T + R

    def update(self, mean: np.ndarray, cov: np.ndarray, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        proj_mean, proj_cov = self.project(mean, cov)
        # K = P H^T S^-1 computed via a linear solve (numerically stabler than an explicit inverse)
        K = np.linalg.solve(proj_cov, (cov @ self._H.T).T).T
        innovation = measurement - proj_mean
        new_mean = mean + K @ innovation
        new_cov = cov - K @ proj_cov @ K.T
        return new_mean, new_cov

    def gating_distance(self, mean: np.ndarray, cov: np.ndarray, measurements: np.ndarray,
                        only_position: bool = False) -> np.ndarray:
        proj_mean, proj_cov = self.project(mean, cov)
        if only_position:
            proj_mean, proj_cov = proj_mean[:2], proj_cov[:2, :2]
            measurements = measurements[:, :2]
        d = measurements - proj_mean
        L = np.linalg.cholesky(proj_cov)
        z = np.linalg.solve(L, d.T)
        return np.sum(z * z, axis=0)


class StaticBoxModel:
    """No-motion model: prediction = last observation, velocity = smoothed frame difference.

    Used by the Centroid tracker as a baseline that shows how much the Kalman filter contributes.
    """

    def __init__(self, smoothing: float = 0.5) -> None:
        self.alpha = smoothing

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.r_[measurement, np.zeros(4)], np.eye(8)

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return mean.copy(), cov

    def update(self, mean: np.ndarray, cov: np.ndarray, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vel = measurement - mean[:4]
        new = mean.copy()
        new[4:] = self.alpha * vel + (1 - self.alpha) * mean[4:]
        new[:4] = measurement
        return new, cov
