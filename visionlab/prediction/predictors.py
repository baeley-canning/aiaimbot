"""Movement predictors.

Mathematical models
-------------------
* ``last``      - last known position (the "unpredictable" baseline every other model must beat)
* ``cv_ls``     - constant velocity, least-squares fit over a sliding window
* ``ca_ls``     - constant acceleration, quadratic least-squares fit
* ``kalman_cv`` - Kalman filter, white-noise-acceleration (constant velocity) model
* ``kalman_ca`` - Kalman filter, white-noise-jerk (constant acceleration) model
* ``holt``      - Holt's linear exponential smoothing with textbook prediction intervals
* ``adaptive``  - constant-velocity Kalman whose process noise adapts online from the innovation sequence
* ``imm``       - Interacting Multiple Model filter mixing CV and CA modes (adaptive manoeuvre handling)

Data-driven
-----------
* ``ridge``     - learns future displacement from the recent motion history of recorded trajectories
                  (ridge regression with symmetry augmentation; falls back to CV until fitted)

All predictors report a 2x2 covariance; the evaluator checks whether those uncertainties are calibrated.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from visionlab.prediction.base import Prediction, Predictor

_MIN_VAR = 1e-6


class LastPositionPredictor(Predictor):
    key = "last"
    label = "Last position (baseline)"
    description = "Assumes the object stays where it was last seen. Every useful model must beat this."
    min_observations = 1

    def _predict(self, horizon: float) -> Prediction:
        t, xy = self._arrays(20)
        x, y = xy[-1]
        if len(t) >= 3:
            v = np.diff(xy, axis=0) / np.maximum(np.diff(t), 1e-6)[:, None]
            var = np.mean(v**2, axis=0) * horizon**2 + 1.0
        else:
            var = np.array([100.0, 100.0]) * max(horizon, 0.05)
        return Prediction(float(x), float(y), np.diag(var), horizon)


class _LeastSquaresPredictor(Predictor):
    order = 1
    default_params = {"window": 8, "meas_std": 1.0}

    def _predict(self, horizon: float) -> Prediction:
        t, xy = self._arrays(int(self.params["window"]))
        tc = t - t[-1]
        cols = [np.ones_like(tc), tc] + ([tc**2 / 2] if self.order >= 2 else [])
        X = np.stack(cols, axis=1)
        beta, *_ = np.linalg.lstsq(X, xy, rcond=None)
        n, p = X.shape
        resid = xy - X @ beta
        floor = float(self.params["meas_std"]) ** 2
        s2 = np.maximum(np.sum(resid**2, axis=0) / max(n - p, 1), floor) if n > p else np.array([floor, floor])
        xs = np.array([1.0, horizon] + ([horizon**2 / 2] if self.order >= 2 else []))
        XtX_inv = np.linalg.pinv(X.T @ X)
        lever = float(xs @ XtX_inv @ xs)
        var = s2 * (1.0 + lever)
        pos = xs @ beta
        vx, vy = (beta[1] + (beta[2] * horizon if self.order >= 2 else 0.0))
        ax, ay = (beta[2] if self.order >= 2 else (0.0, 0.0))
        return Prediction(float(pos[0]), float(pos[1]), np.diag(var), horizon, float(vx), float(vy), float(ax), float(ay))


class ConstantVelocityPredictor(_LeastSquaresPredictor):
    key = "cv_ls"
    label = "Constant velocity (least squares)"
    description = "Fits a straight line through the last N observations."
    order = 1
    min_observations = 2


class ConstantAccelerationPredictor(_LeastSquaresPredictor):
    key = "ca_ls"
    label = "Constant acceleration (least squares)"
    description = "Fits a parabola through the last N observations (captures turning / speeding up)."
    order = 2
    min_observations = 3
    default_params = {"window": 12, "meas_std": 1.0}


# ---------------------------------------------------------------------------------------------- Kalman
def _F(dt: float, order: int) -> np.ndarray:
    if order == 1:
        return np.array([[1.0, dt], [0.0, 1.0]])
    return np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])


def _Q(dt: float, q: float, order: int) -> np.ndarray:
    if order == 1:  # white-noise acceleration
        return q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    return q * np.array([  # white-noise jerk
        [dt**5 / 20, dt**4 / 8, dt**3 / 6],
        [dt**4 / 8, dt**3 / 3, dt**2 / 2],
        [dt**3 / 6, dt**2 / 2, dt],
    ])


class _AxisKalman:
    """Independent 1-D Kalman filter per axis (position measured)."""

    def __init__(self, order: int, q: float, r: float, init_vel_std: float) -> None:
        self.order, self.q, self.r = order, q, r
        n = order + 1
        self.x = np.zeros(n)
        self.P = np.diag([r, init_vel_std**2] + ([init_vel_std**2] if order == 2 else []))
        self.initialised = False

    def step(self, z: float, dt: float, q_scale: float = 1.0) -> float:
        """Predict by dt then update with z. Returns normalised innovation squared (NIS)."""
        if not self.initialised:
            self.x[0] = z
            self.initialised = True
            return 1.0
        F = _F(dt, self.order)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + _Q(dt, self.q * q_scale, self.order)
        S = self.P[0, 0] + self.r
        innov = z - self.x[0]
        K = self.P[:, 0] / S
        self.x = self.x + K * innov
        self.P = self.P - np.outer(K, self.P[0, :])
        return innov * innov / S

    def forecast(self, h: float, q_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        F = _F(h, self.order)
        return F @ self.x, F @ self.P @ F.T + _Q(h, self.q * q_scale, self.order)


class KalmanCVPredictor(Predictor):
    key = "kalman_cv"
    label = "Kalman filter (constant velocity)"
    description = "Optimal linear filter for noisy observations of a constant-velocity object with random accelerations."
    min_observations = 2
    order = 1
    default_params = {"process_noise": 3000.0, "meas_std": 2.0, "init_vel_std": 300.0}

    def reset(self) -> None:
        super().reset()
        p = self.params
        self.ax_f = [_AxisKalman(self.order, float(p["process_noise"]), float(p["meas_std"]) ** 2, float(p["init_vel_std"]))
                     for _ in range(2)]
        self.q_scale = 1.0

    def _on_observe(self, t: float, x: float, y: float) -> None:
        dt = t - self.t[-2] if len(self.t) >= 2 else 0.0
        nis = [f.step(z, dt, self.q_scale) for f, z in zip(self.ax_f, (x, y), strict=True)]
        self._after_step(float(np.mean(nis)))

    def _after_step(self, nis: float) -> None:
        pass

    def _predict(self, horizon: float) -> Prediction:
        (mx, Px), (my, Py) = (f.forecast(horizon, self.q_scale) for f in self.ax_f)
        cov = np.diag([max(Px[0, 0], _MIN_VAR), max(Py[0, 0], _MIN_VAR)])
        ax = mx[2] if self.order == 2 else 0.0
        ay = my[2] if self.order == 2 else 0.0
        return Prediction(float(mx[0]), float(my[0]), cov, horizon, float(mx[1]), float(my[1]), float(ax), float(ay),
                          extra={"q_scale": round(self.q_scale, 3)} if self.q_scale != 1.0 else {})


class KalmanCAPredictor(KalmanCVPredictor):
    key = "kalman_ca"
    label = "Kalman filter (constant acceleration)"
    description = "Kalman filter that also estimates acceleration (white-noise jerk model)."
    min_observations = 3
    order = 2
    default_params = {"process_noise": 20000.0, "meas_std": 2.0, "init_vel_std": 300.0}


class AdaptiveKalmanPredictor(KalmanCVPredictor):
    key = "adaptive"
    label = "Adaptive Kalman (innovation-based)"
    description = ("Constant-velocity Kalman whose process noise is scaled online: if observations keep surprising "
                   "the filter (high innovation), it trusts its motion model less.")

    def _after_step(self, nis: float) -> None:
        self._ema = getattr(self, "_ema", 1.0) * 0.85 + 0.15 * nis
        if self._ema > 1.6:
            self.q_scale = min(self.q_scale * 1.25, 200.0)
        elif self._ema < 0.6:
            self.q_scale = max(self.q_scale * 0.9, 0.01)


# ---------------------------------------------------------------------------------------------- IMM
class IMMPredictor(Predictor):
    key = "imm"
    label = "IMM (constant velocity + constant acceleration)"
    description = ("Interacting Multiple Model filter: runs CV and CA Kalman models in parallel and mixes them by "
                   "how well each explains recent motion. Reports the probability of each motion mode.")
    min_observations = 3
    default_params = {"q_cv": 1500.0, "q_ca": 30000.0, "meas_std": 2.0, "p_stay": 0.95, "init_vel_std": 300.0}

    def reset(self) -> None:
        super().reset()
        p = self.params
        self.r = float(p["meas_std"]) ** 2
        self.mu = np.array([0.5, 0.5])
        ps = float(p["p_stay"])
        self.trans = np.array([[ps, 1 - ps], [1 - ps, ps]])
        iv = float(p["init_vel_std"]) ** 2
        # per model, per axis 3-state [p, v, a]
        self.x = np.zeros((2, 2, 3))
        self.P = np.tile(np.diag([self.r, iv, iv]), (2, 2, 1, 1))
        self.init = False

    def _model_FQ(self, j: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
        if j == 0:  # CV embedded in 3-state: acceleration is forced to zero
            F = np.array([[1.0, dt, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
            Q = np.zeros((3, 3))
            Q[:2, :2] = _Q(dt, float(self.params["q_cv"]), 1)
            Q[2, 2] = 1e-6
            return F, Q
        return _F(dt, 2), _Q(dt, float(self.params["q_ca"]), 2)

    def _on_observe(self, t: float, x: float, y: float) -> None:
        z = np.array([x, y])
        if not self.init:
            self.x[:, :, 0] = z[None, :]
            self.init = True
            return
        dt = t - self.t[-2]
        c = self.trans.T @ self.mu  # predicted mode probabilities
        mix = (self.trans * self.mu[:, None]) / np.maximum(c[None, :], 1e-12)  # mix[i, j] = P(i | j)
        new_x = np.zeros_like(self.x)
        new_P = np.zeros_like(self.P)
        log_l = np.zeros(2)
        for j in range(2):
            F, Q = self._model_FQ(j, dt)
            for a in range(2):
                x0 = sum(mix[i, j] * self.x[i, a] for i in range(2))
                P0 = sum(mix[i, j] * (self.P[i, a] + np.outer(self.x[i, a] - x0, self.x[i, a] - x0)) for i in range(2))
                xp = F @ x0
                Pp = F @ P0 @ F.T + Q
                S = Pp[0, 0] + self.r
                innov = z[a] - xp[0]
                K = Pp[:, 0] / S
                new_x[j, a] = xp + K * innov
                new_P[j, a] = Pp - np.outer(K, Pp[0, :])
                log_l[j] += -0.5 * (innov * innov / S + math.log(2 * math.pi * S))
        log_w = log_l + np.log(np.maximum(c, 1e-12))
        w = np.exp(log_w - log_w.max())
        self.mu = w / w.sum()
        self.x, self.P = new_x, new_P

    def _predict(self, horizon: float) -> Prediction:
        means = np.zeros((2, 2, 3))
        covs = np.zeros((2, 2, 3, 3))
        for j in range(2):
            F, Q = self._model_FQ(j, horizon)
            for a in range(2):
                means[j, a] = F @ self.x[j, a]
                covs[j, a] = F @ self.P[j, a] @ F.T + Q
        m = np.einsum("j,jak->ak", self.mu, means)
        var = np.zeros(2)
        for a in range(2):
            var[a] = sum(self.mu[j] * (covs[j, a, 0, 0] + (means[j, a, 0] - m[a, 0]) ** 2) for j in range(2))
        return Prediction(float(m[0, 0]), float(m[1, 0]), np.diag(np.maximum(var, _MIN_VAR)), horizon,
                          float(m[0, 1]), float(m[1, 1]), float(m[0, 2]), float(m[1, 2]),
                          extra={"p_cv": round(float(self.mu[0]), 3), "p_ca": round(float(self.mu[1]), 3)})


# ---------------------------------------------------------------------------------------------- Holt
class HoltPredictor(Predictor):
    key = "holt"
    label = "Exponential smoothing (Holt linear)"
    description = "Double exponential smoothing of position and trend; robust to jitter, slower to react."
    min_observations = 3
    default_params = {"alpha": 0.5, "beta": 0.3}

    def reset(self) -> None:
        super().reset()
        self.level = np.zeros(2)
        self.trend = np.zeros(2)  # per second
        self.err_sq: list[np.ndarray] = []

    def _on_observe(self, t: float, x: float, y: float) -> None:
        z = np.array([x, y])
        if len(self.t) == 1:
            self.level = z
            return
        dt = max(t - self.t[-2], 1e-6)
        a, b = float(self.params["alpha"]), float(self.params["beta"])
        pred = self.level + self.trend * dt
        err = z - pred
        if len(self.t) > 2:
            self.err_sq.append(err**2)
            self.err_sq = self.err_sq[-50:]
        self.level = pred + a * err
        self.trend = self.trend + a * b * err / dt

    def _predict(self, horizon: float) -> Prediction:
        dt = self._step_dt()
        k = max(1.0, horizon / max(dt, 1e-6))
        a, b = float(self.params["alpha"]), float(self.params["beta"])
        s2 = np.mean(self.err_sq, axis=0) if self.err_sq else np.array([4.0, 4.0])
        js = np.arange(1, int(math.ceil(k)))
        factor = 1.0 + float(np.sum(a**2 * (1 + js * b) ** 2)) if len(js) else 1.0
        pos = self.level + self.trend * horizon
        return Prediction(float(pos[0]), float(pos[1]), np.diag(np.maximum(s2 * factor, _MIN_VAR)), horizon,
                          float(self.trend[0]), float(self.trend[1]))


# ---------------------------------------------------------------------------------------------- learned
class RidgePredictor(Predictor):
    key = "ridge"
    label = "Learned (ridge regression on motion history)"
    description = ("Learns how objects in *your* recorded footage tend to move: maps the last k velocity samples to "
                   "the future displacement. Must be fitted on recorded trajectories; falls back to constant velocity "
                   "until then.")
    min_observations = 2
    requires_fit = True
    default_params = {"history": 6, "l2": 1.0}

    def __init__(self, **params: Any) -> None:
        self.dt: float | None = None
        self._train: list[np.ndarray] = []
        self._models: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        super().__init__(**params)
        self._fallback = ConstantVelocityPredictor()

    def reset(self) -> None:
        super().reset()
        if hasattr(self, "_fallback"):
            self._fallback.reset()

    def _on_observe(self, t: float, x: float, y: float) -> None:
        self._fallback.observe(t, x, y)

    @property
    def fitted(self) -> bool:
        return self.dt is not None and bool(self._train)

    def fit(self, trajectories: list[np.ndarray]) -> None:
        trajs = [np.asarray(tr, dtype=float) for tr in trajectories if len(tr) >= int(self.params["history"]) + 3]
        if not trajs:
            return
        dts = np.concatenate([np.diff(tr[:, 0]) for tr in trajs])
        self.dt = float(np.median(dts[dts > 0])) if np.any(dts > 0) else 1 / 30
        self._train = []
        for tr in trajs:
            tt = np.arange(tr[0, 0], tr[-1, 0], self.dt)
            if len(tt) < int(self.params["history"]) + 3:
                continue
            res = np.stack([np.interp(tt, tr[:, 0], tr[:, 1]), np.interp(tt, tr[:, 0], tr[:, 2])], axis=1)
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):  # symmetry augmentation
                self._train.append(res * np.array([sx, sy]))
            self._train.append(res[:, ::-1].copy())  # axis swap
        self._models.clear()

    def _model(self, steps: int) -> tuple[np.ndarray, np.ndarray] | None:
        if steps in self._models:
            return self._models[steps]
        k = int(self.params["history"])
        X, Y = [], []
        for res in self._train:
            v = np.diff(res, axis=0)
            for i in range(k, len(res) - steps):
                X.append(v[i - k:i].ravel())
                Y.append(res[i + steps] - res[i])
        if len(X) < 10:
            return None
        X_arr, Y_arr = np.asarray(X), np.asarray(Y)
        Xb = np.hstack([X_arr, np.ones((len(X_arr), 1))])
        lam = float(self.params["l2"])
        W = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ Y_arr)
        resid = Y_arr - Xb @ W
        cov = np.cov(resid.T) + np.eye(2) * 1e-3
        self._models[steps] = (W, cov)
        return self._models[steps]

    def _predict(self, horizon: float) -> Prediction:
        k = int(self.params["history"])
        if not self.fitted or self.dt is None:
            p = self._fallback.predict(horizon)
            assert p is not None
            p.extra["fallback"] = True
            return p
        t, xy = self._arrays()
        tt = t[-1] - self.dt * np.arange(k, -1, -1)
        if tt[0] < t[0]:
            p = self._fallback.predict(horizon)
            assert p is not None
            p.extra["fallback"] = True
            return p
        res = np.stack([np.interp(tt, t, xy[:, 0]), np.interp(tt, t, xy[:, 1])], axis=1)
        steps = max(1, int(round(horizon / self.dt)))
        model = self._model(steps)
        if model is None:
            p = self._fallback.predict(horizon)
            assert p is not None
            p.extra["fallback"] = True
            return p
        W, cov = model
        feat = np.r_[np.diff(res, axis=0).ravel(), 1.0]
        disp = feat @ W
        v = (res[-1] - res[-2]) / self.dt
        return Prediction(float(xy[-1, 0] + disp[0]), float(xy[-1, 1] + disp[1]), cov, horizon, float(v[0]), float(v[1]))


PREDICTORS: dict[str, type[Predictor]] = {
    cls.key: cls for cls in (
        LastPositionPredictor, ConstantVelocityPredictor, ConstantAccelerationPredictor, KalmanCVPredictor,
        KalmanCAPredictor, HoltPredictor, AdaptiveKalmanPredictor, IMMPredictor, RidgePredictor,
    )
}


def create_predictor(key: str, **params: Any) -> Predictor:
    if key not in PREDICTORS:
        raise KeyError(f"Unknown predictor '{key}'. Available: {', '.join(PREDICTORS)}")
    return PREDICTORS[key](**params)
