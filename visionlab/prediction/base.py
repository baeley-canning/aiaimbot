"""Predictor interface.

A predictor consumes timestamped 2-D observations ``(t, x, y)`` one at a time and can, at any point,
forecast the position at ``t_last + horizon`` together with a 2x2 position covariance. The covariance is
what lets VisionLab *measure* whether a movement is predictable rather than assuming it is.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Prediction:
    x: float
    y: float
    cov: np.ndarray  # 2x2 position covariance at the horizon
    horizon: float
    vx: float = 0.0
    vy: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def sigma(self) -> float:
        """Radial 1-sigma uncertainty (sqrt of the largest eigenvalue)."""
        return float(math.sqrt(max(np.linalg.eigvalsh(self.cov).max(), 0.0)))

    def ellipse(self, prob: float = 0.95) -> tuple[float, float, float]:
        """Confidence ellipse (semi-axis a, semi-axis b, angle in degrees) containing ``prob`` mass."""
        chi2 = -2.0 * math.log(1.0 - prob)  # chi-square quantile for 2 DoF
        vals, vecs = np.linalg.eigh(self.cov)
        vals = np.clip(vals, 1e-9, None)
        a, b = math.sqrt(chi2 * vals[1]), math.sqrt(chi2 * vals[0])
        angle = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
        return a, b, angle

    def to_dict(self) -> dict[str, Any]:
        return {"x": round(self.x, 2), "y": round(self.y, 2), "horizon": self.horizon,
                "vx": round(self.vx, 3), "vy": round(self.vy, 3), "ax": round(self.ax, 3), "ay": round(self.ay, 3),
                "sigma": round(self.sigma, 3), "cov": self.cov.round(4).tolist(), **self.extra}


class Predictor(ABC):
    key: str = "base"
    label: str = "Base"
    description: str = ""
    min_observations: int = 2
    requires_fit: bool = False
    default_params: dict[str, Any] = {}

    def __init__(self, **params: Any) -> None:
        self.params = {**self.default_params, **params}
        self.reset()

    def reset(self) -> None:
        self.t: list[float] = []
        self.xy: list[tuple[float, float]] = []

    def observe(self, t: float, x: float, y: float) -> None:
        if self.t and t <= self.t[-1]:
            return  # ignore non-monotonic timestamps
        self.t.append(float(t))
        self.xy.append((float(x), float(y)))
        self._on_observe(float(t), float(x), float(y))

    def _on_observe(self, t: float, x: float, y: float) -> None:
        pass

    @property
    def ready(self) -> bool:
        return len(self.t) >= self.min_observations

    def predict(self, horizon: float) -> Prediction | None:
        if not self.ready:
            return None
        return self._predict(float(horizon))

    @abstractmethod
    def _predict(self, horizon: float) -> Prediction:
        ...

    def fit(self, trajectories: list[np.ndarray]) -> None:  # noqa: B027 - optional hook
        """Learn parameters from training trajectories (only for data-driven predictors)."""

    # helpers -------------------------------------------------------------------------------
    def _arrays(self, window: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        t = np.asarray(self.t[-window:] if window else self.t)
        xy = np.asarray(self.xy[-window:] if window else self.xy)
        return t, xy

    def _step_dt(self) -> float:
        if len(self.t) < 2:
            return 1 / 30
        return float(np.median(np.diff(self.t[-10:])))
