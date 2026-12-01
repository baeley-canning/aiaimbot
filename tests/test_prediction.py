from __future__ import annotations

import numpy as np
import pytest

from visionlab.prediction import PREDICTORS, create_predictor
from visionlab.prediction.evaluation import evaluate_predictors, rollout, split_trajectories
from visionlab.prediction.synthetic import generate, generate_set


def feed(pred, traj):
    for t, x, y in traj:
        pred.observe(t, x, y)
    return pred


def test_constant_velocity_exact_on_linear():
    traj = generate("linear", noise=0.0, seed=1)
    p = feed(create_predictor("cv_ls"), traj[:60]).predict(0.5)
    t_target = traj[59, 0] + 0.5
    tx = np.interp(t_target, traj[:, 0], traj[:, 1])
    assert p.x == pytest.approx(tx, abs=0.5)


def test_constant_acceleration_exact_on_quadratic():
    traj = generate("accelerating", noise=0.0, seed=2)
    p = feed(create_predictor("ca_ls"), traj[:60]).predict(0.5)
    tx = np.interp(traj[59, 0] + 0.5, traj[:, 0], traj[:, 1])
    ty = np.interp(traj[59, 0] + 0.5, traj[:, 0], traj[:, 2])
    assert np.hypot(p.x - tx, p.y - ty) < 1.0
    assert abs(p.ax) + abs(p.ay) > 10  # acceleration actually estimated


@pytest.mark.parametrize("key", list(PREDICTORS))
def test_every_predictor_runs_and_reports_uncertainty(key):
    traj = generate("circular", noise=1.0, seed=3)
    pred = create_predictor(key)
    if pred.requires_fit:
        pred.fit([generate("circular", seed=s) for s in range(4, 8)])
    feed(pred, traj[:50])
    p = pred.predict(0.25)
    assert p is not None and np.isfinite(p.x) and np.isfinite(p.y)
    assert p.cov.shape == (2, 2) and p.sigma > 0


def test_kalman_beats_baseline_on_linear_and_skill_is_reported():
    trajs = [generate("linear", noise=2.0, seed=s) for s in range(5)]
    reps = {r.key: r for r in evaluate_predictors(trajs, ["last", "kalman_cv", "cv_ls"], horizons=[0.5])}
    assert reps["kalman_cv"].horizons[0].skill > 0.8
    assert reps["last"].horizons[0].skill == pytest.approx(0.0)


def test_random_walk_is_flagged_as_hard_to_predict():
    trajs = [generate("random_walk", seed=s) for s in range(6)]
    reps = {r.key: r for r in evaluate_predictors(trajs, ["kalman_cv", "ca_ls"], horizons=[1.0])}
    # far less predictable than linear motion - skill is low (often <= 0)
    assert reps["kalman_cv"].horizons[0].skill < 0.6


def test_imm_reports_mode_probabilities():
    traj = generate("accelerating", noise=1.0, seed=9)
    p = feed(create_predictor("imm"), traj).predict(0.3)
    assert set(p.extra) >= {"p_cv", "p_ca"} and abs(p.extra["p_cv"] + p.extra["p_ca"] - 1) < 1e-6


def test_ridge_learns_and_split_is_by_trajectory():
    data = generate_set(per_pattern=4, patterns=["circular", "sinusoidal"])
    trajs = [t for v in data.values() for t in v]
    train, test = split_trajectories(trajs, 0.25, seed=0)
    assert len(train) + len(test) == len(trajs) and len(test) == 2
    reps = {r.key: r for r in evaluate_predictors(test, ["ridge", "last"], horizons=[0.25], fit_trajectories=train)}
    assert reps["ridge"].horizons[0].skill > 0.3


def test_rollout_shapes():
    out = rollout(generate("linear", seed=4), "kalman_cv", 0.5)
    assert len(out["t"]) == len(out["x"]) == len(out["error"]) > 0
