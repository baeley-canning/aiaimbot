"""Evaluate predictors against observed trajectories.

For every observation after a warm-up, each predictor forecasts the position ``h`` seconds ahead; the truth
is linearly interpolated from the trajectory. Reported per horizon:

* ADE / median / RMSE / P90 of the Euclidean error
* **skill** = 1 - error / error_of_last_position_baseline. Skill <= 0 means the model does no better than
  assuming the object stops: that movement was *not* predictable at that horizon.
* **coverage68 / coverage95** - share of true positions inside the predicted 68% / 95% uncertainty
  region. A well-calibrated predictor scores ~0.68 / ~0.95; lower means over-confident.
* **NLL** - Gaussian negative log-likelihood (rewards accuracy *and* honest uncertainty)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from visionlab.prediction.predictors import create_predictor

CHI2_68 = 2.2789  # chi-square quantile, 2 DoF
CHI2_95 = 5.9915


@dataclass
class HorizonMetrics:
    horizon: float
    n: int
    ade: float
    median: float
    rmse: float
    p90: float
    skill: float
    coverage68: float
    coverage95: float
    nll: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PredictorReport:
    key: str
    label: str
    horizons: list[HorizonMetrics] = field(default_factory=list)
    samples: list[dict[str, Any]] = field(default_factory=list)  # for plotting a chosen trajectory

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "label": self.label, "horizons": [h.to_dict() for h in self.horizons]}


def as_array(traj: Any) -> np.ndarray:
    arr = np.asarray(traj, dtype=float).reshape(-1, 3)
    order = np.argsort(arr[:, 0], kind="stable")
    arr = arr[order]
    keep = np.concatenate([[True], np.diff(arr[:, 0]) > 0])
    return arr[keep]


def _errors(key: str, params: dict[str, Any], trajectories: list[np.ndarray], horizons: list[float], warmup: int,
            stride: int, fit_data: list[np.ndarray] | None) -> dict[float, list[tuple[float, float, float]]]:
    """Returns {horizon: [(error, mahalanobis^2, nll), ...]}."""
    out: dict[float, list[tuple[float, float, float]]] = {h: [] for h in horizons}
    template = create_predictor(key, **params)
    if template.requires_fit and fit_data:
        template.fit(fit_data)
    for traj in trajectories:
        pred = template
        pred.reset()
        t, x, y = traj[:, 0], traj[:, 1], traj[:, 2]
        for i in range(len(traj)):
            pred.observe(t[i], x[i], y[i])
            if i < warmup or (i - warmup) % stride:
                continue
            for h in horizons:
                tt = t[i] + h
                if tt > t[-1]:
                    continue
                p = pred.predict(h)
                if p is None:
                    continue
                tx, ty = np.interp(tt, t, x), np.interp(tt, t, y)
                e = np.array([tx - p.x, ty - p.y])
                cov = p.cov + np.eye(2) * 1e-6
                try:
                    m2 = float(e @ np.linalg.solve(cov, e))
                    nll = 0.5 * (m2 + math.log(max(np.linalg.det(cov), 1e-12)) + 2 * math.log(2 * math.pi))
                except np.linalg.LinAlgError:
                    m2, nll = float("inf"), float("inf")
                out[h].append((float(np.hypot(*e)), m2, nll))
    return out


def evaluate_predictors(
    trajectories: list[Any],
    predictor_keys: list[str],
    horizons: list[float] | None = None,
    params: dict[str, dict[str, Any]] | None = None,
    warmup: int = 5,
    stride: int = 1,
    fit_trajectories: list[Any] | None = None,
) -> list[PredictorReport]:
    """Compare predictors on the same trajectories. ``fit_trajectories`` train data-driven predictors and should
    be disjoint from ``trajectories`` (use :func:`split_trajectories`)."""
    horizons = horizons or [0.1, 0.25, 0.5, 1.0]
    params = params or {}
    trajs = [a for a in (as_array(t) for t in trajectories) if len(a) > warmup + 2]
    fit = [as_array(t) for t in fit_trajectories] if fit_trajectories else None
    baseline = _errors("last", {}, trajs, horizons, warmup, stride, None)
    base_err = {h: float(np.mean([e for e, _, _ in v])) if v else float("nan") for h, v in baseline.items()}
    reports = []
    for key in predictor_keys:
        res = baseline if key == "last" else _errors(key, params.get(key, {}), trajs, horizons, warmup, stride, fit)
        rep = PredictorReport(key, create_predictor(key).label)
        for h in horizons:
            vals = res[h]
            if not vals:
                rep.horizons.append(HorizonMetrics(h, 0, *([float("nan")] * 8)))
                continue
            err = np.array([v[0] for v in vals])
            m2 = np.array([v[1] for v in vals])
            nll = np.array([v[2] for v in vals])
            ade = float(err.mean())
            rep.horizons.append(HorizonMetrics(
                horizon=h, n=len(err), ade=round(ade, 3), median=round(float(np.median(err)), 3),
                rmse=round(float(np.sqrt(np.mean(err**2))), 3), p90=round(float(np.percentile(err, 90)), 3),
                skill=round(1.0 - ade / base_err[h], 4) if base_err[h] and base_err[h] > 0 else float("nan"),
                coverage68=round(float(np.mean(m2 <= CHI2_68)), 3), coverage95=round(float(np.mean(m2 <= CHI2_95)), 3),
                nll=round(float(np.median(nll[np.isfinite(nll)])) if np.isfinite(nll).any() else float("nan"), 3),
            ))
        reports.append(rep)
    return reports


def split_trajectories(trajectories: list[Any], test_fraction: float = 0.3, seed: int = 0) -> tuple[list[Any], list[Any]]:
    """Split by whole trajectory (never leak future positions of the same object into training)."""
    idx = np.random.default_rng(seed).permutation(len(trajectories))
    n_test = max(1, int(round(len(trajectories) * test_fraction))) if len(trajectories) > 1 else 0
    test = [trajectories[i] for i in idx[:n_test]]
    train = [trajectories[i] for i in idx[n_test:]]
    return train, test


def rollout(traj: Any, key: str, horizon: float, params: dict[str, Any] | None = None, warmup: int = 5,
            fit_trajectories: list[Any] | None = None) -> dict[str, np.ndarray]:
    """Per-step forecasts for one trajectory (for plotting predicted vs actual)."""
    arr = as_array(traj)
    pred = create_predictor(key, **(params or {}))
    if pred.requires_fit and fit_trajectories:
        pred.fit([as_array(t) for t in fit_trajectories])
    t_src, px, py, sig, err = [], [], [], [], []
    for i in range(len(arr)):
        pred.observe(*arr[i])
        if i < warmup or arr[i, 0] + horizon > arr[-1, 0]:
            continue
        p = pred.predict(horizon)
        if p is None:
            continue
        tx = np.interp(arr[i, 0] + horizon, arr[:, 0], arr[:, 1])
        ty = np.interp(arr[i, 0] + horizon, arr[:, 0], arr[:, 2])
        t_src.append(arr[i, 0])
        px.append(p.x)
        py.append(p.y)
        sig.append(p.sigma)
        err.append(float(np.hypot(tx - p.x, ty - p.y)))
    return {"t": np.array(t_src), "x": np.array(px), "y": np.array(py), "sigma": np.array(sig), "error": np.array(err)}
