"""Synthetic trajectories with known motion models - for testing predictors and as a research sandbox."""
from __future__ import annotations

import math

import numpy as np

PATTERNS = ["linear", "accelerating", "circular", "sinusoidal", "random_walk", "evasive", "stop_and_go"]


def generate(pattern: str, seconds: float = 6.0, fps: float = 30.0, noise: float = 1.5, seed: int = 0) -> np.ndarray:
    """Return an (N, 3) array of ``[t, x, y]`` in pixels."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fps)
    t = np.arange(n) / fps
    x0, y0 = rng.uniform(100, 400, 2)
    speed = rng.uniform(80, 250)
    ang = rng.uniform(0, 2 * math.pi)
    vx, vy = speed * math.cos(ang), speed * math.sin(ang)
    if pattern == "linear":
        x, y = x0 + vx * t, y0 + vy * t
    elif pattern == "accelerating":
        a = rng.uniform(40, 120)
        x, y = x0 + vx * t + 0.5 * a * math.cos(ang) * t**2, y0 + vy * t + 0.5 * a * math.sin(ang) * t**2
    elif pattern == "circular":
        r, w = rng.uniform(60, 200), rng.uniform(0.6, 2.0)
        x, y = x0 + r * np.cos(w * t), y0 + r * np.sin(w * t)
    elif pattern == "sinusoidal":
        amp, w = rng.uniform(20, 80), rng.uniform(1.0, 4.0)
        x = x0 + vx * t
        y = y0 + amp * np.sin(w * t)
    elif pattern == "random_walk":  # Brownian velocity: genuinely unpredictable beyond short horizons
        v = np.cumsum(rng.normal(0, 40, size=(n, 2)), axis=0) / math.sqrt(fps)
        pos = np.cumsum(v / fps, axis=0)
        x, y = x0 + pos[:, 0], y0 + pos[:, 1]
    elif pattern == "evasive":  # constant speed, random abrupt direction changes
        pos = np.zeros((n, 2))
        heading = ang
        next_turn = rng.uniform(0.3, 1.0)
        for i in range(1, n):
            if t[i] >= next_turn:
                heading += rng.uniform(-2.2, 2.2)
                next_turn = t[i] + rng.uniform(0.3, 1.0)
            pos[i] = pos[i - 1] + speed / fps * np.array([math.cos(heading), math.sin(heading)])
        x, y = x0 + pos[:, 0], y0 + pos[:, 1]
    elif pattern == "stop_and_go":
        moving = (t % 2.0) < 1.2
        step = np.where(moving, 1.0, 0.0) / fps
        d = np.cumsum(step)
        x, y = x0 + vx * d, y0 + vy * d
    else:
        raise ValueError(f"unknown pattern {pattern}")
    x = x + rng.normal(0, noise, n)
    y = y + rng.normal(0, noise, n)
    return np.stack([t, x, y], axis=1)


def generate_set(per_pattern: int = 5, patterns: list[str] | None = None, **kw: float) -> dict[str, list[np.ndarray]]:
    out = {}
    for pi, p in enumerate(patterns or PATTERNS):
        out[p] = [generate(p, seed=1000 * pi + i, **kw) for i in range(per_pattern)]  # type: ignore[arg-type]
    return out
