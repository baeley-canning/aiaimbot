"""Shared fixtures: every test gets an isolated data root and config dir."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    from visionlab.core import settings as settings_mod

    data = tmp_path / "data"
    cfg = tmp_path / "config"
    monkeypatch.setenv("VISIONLAB_DATA_ROOT", str(data))
    monkeypatch.setenv("VISIONLAB_CONFIG_DIR", str(cfg))
    s = settings_mod.AppSettings(data_root=str(data))
    # reuse the real model cache so GPU tests do not re-download weights
    real_cache = Path.home() / "VisionLabData" / "model_cache"
    settings_mod.set_settings(s)
    if real_cache.exists():
        monkeypatch.setattr(settings_mod.AppSettings, "model_cache_dir", property(lambda self: real_cache))
    yield s
    settings_mod.set_settings(None)  # type: ignore[arg-type]


@pytest.fixture
def project(tmp_path):
    from visionlab.core.project import Project

    p = Project.create(tmp_path / "projects", "Test Project", "unit test", ["Target", "Enemy", "Friendly"])
    yield p
    p.close()


def make_image(w: int = 320, h: int = 240, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)


@pytest.fixture
def labeled_project(project):
    """Project with 20 images: 16 labeled (1-2 boxes), 4 negatives."""
    from visionlab.core.project import Annotation

    cls = {c.name: c.id for c in project.list_classes()}
    for i in range(20):
        image_id, _ = project.add_image_array(make_image(seed=i), f"img_{i}.jpg")
        if i < 16:
            project.add_annotation(Annotation(image_id, cls["Target"], 10 + i, 20, 50, 40))
            if i % 2:
                project.add_annotation(Annotation(image_id, cls["Enemy"], 150, 100, 60, 80))
        else:
            project.mark_negative(image_id)
    return project
