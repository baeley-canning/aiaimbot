from __future__ import annotations

import numpy as np
import pytest

from visionlab.benchmarking.evaluator import GroundTruth, evaluate
from visionlab.models.base import Detections
from visionlab.training.recommend import estimate_train_vram, recommend


def gts():
    return [GroundTruth(np.array([[10, 10, 50, 50], [100, 100, 150, 160]], float), ["cat", "dog"]),
            GroundTruth(np.array([[20, 20, 60, 70]], float), ["cat"])]


def test_perfect_predictions():
    preds = [Detections.from_arrays(g.boxes, [0.9] * len(g.labels), list(range(len(g.labels))), g.labels) for g in gts()]
    preds = [Detections(p.xyxy, p.confidence, p.class_id, g.labels) for p, g in zip(preds, gts())]
    r = evaluate(gts(), preds)
    assert r.map50 == pytest.approx(1.0) and r.map50_95 == pytest.approx(1.0)
    assert r.precision == 1.0 and r.recall == 1.0


def test_no_predictions_and_wrong_class():
    empty = [Detections.empty(), Detections.empty()]
    assert evaluate(gts(), empty).map50 == 0.0
    wrong = [Detections(g.boxes.astype(np.float32), np.full(len(g.labels), 0.9, np.float32),
                        np.zeros(len(g.labels), np.int32), ["bird"] * len(g.labels)) for g in gts()]
    r = evaluate(gts(), wrong)
    assert r.map50 == 0.0 and r.precision == 0.0


def test_partial_and_localisation():
    g = gts()
    shifted = [Detections(np.array([[12, 12, 52, 52]], np.float32), np.array([0.8], np.float32), np.array([0], np.int32), ["cat"]),
               Detections.empty()]
    r = evaluate(g, shifted)
    assert 0 < r.map50 < 1 and r.map50_95 < r.map50  # loose box: fine at IoU .5, penalised at .95
    assert r.per_class["cat"]["gt"] == 2


def test_recommendation_fits_budget():
    rec = recommend("yolo26", "n", "balanced", free_vram_mb=6000, n_images=500, cpu_threads=16)
    assert rec.est_vram_mb <= 6000 * 0.75
    assert rec.batch >= 8 and rec.workers <= 8
    low = recommend("yolo26", "n", "low_memory", free_vram_mb=6000, n_images=500)
    assert low.batch < rec.batch and low.imgsz < rec.imgsz
    rf = recommend("rfdetr", None, "balanced", free_vram_mb=6000, n_images=500)
    assert rf.batch * rf.grad_accum_steps >= 8 and rf.imgsz % 32 == 0


def test_low_vram_degrades_gracefully():
    rec = recommend("rfdetr", "small", "balanced", free_vram_mb=1500)
    assert rec.batch >= 1 and rec.notes


def test_memory_model_monotonic():
    from visionlab.models.registry import get_adapter_class

    v = get_adapter_class("yolo26").info.variant("n")
    assert estimate_train_vram(v, 640, 16) > estimate_train_vram(v, 640, 8) > estimate_train_vram(v, 480, 8)
