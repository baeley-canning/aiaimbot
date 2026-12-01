"""Benchmark orchestration.

Every model is benchmarked in a **fresh subprocess** (``python -m visionlab.benchmarking.worker job.json``)
so GPU memory measurements are not polluted by previously loaded models, and all models see exactly the
same images, resolution list, confidence threshold, warm-up and iteration counts.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from visionlab.core.project import Project

log = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    name: str
    models: list[dict[str, Any]]  # ModelSpec dicts
    source: str = "test"  # test | val | labeled | video
    video_path: str | None = None
    max_images: int = 200
    max_frames: int = 300
    resolutions: list[int] = field(default_factory=lambda: [640])
    conf: float = 0.25
    eval_conf: float = 0.001  # low threshold for mAP (COCO convention)
    warmup: int = 10
    device: str = "auto"
    precision: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_test_material(project: Project, source: str = "test", max_images: int = 200) -> list[dict[str, Any]]:
    """Images + ground truth (class names) from the project. Falls back test -> val -> all labeled."""
    names = {c.id: c.name for c in project.list_classes()}
    order = {"test": ["test", "val", None], "val": ["val", "test", None], "labeled": [None]}.get(source, [None])
    images = []
    for split in order:
        images = [im for im in project.list_images(split=split) if im.status in ("labeled", "negative")] if split else \
            [im for im in project.list_images() if im.status in ("labeled", "negative")]
        if images:
            break
    images = images[:max_images]
    all_anns = project.all_annotations()
    material = []
    for im in images:
        anns = [a for a in all_anns.get(im.id, []) if a.verified]
        material.append({
            "path": str(project.image_path(im)), "image_id": im.id,
            "boxes": [[a.x, a.y, a.x + a.w, a.y + a.h] for a in anns],
            "labels": [names.get(a.class_id, "?") for a in anns],
        })
    return material


def write_job(project: Project, cfg: BenchmarkConfig, spec: dict[str, Any], material: list[dict[str, Any]],
              out_dir: Path, index: int) -> Path:
    job = {"config": cfg.to_dict(), "spec": spec, "material": material,
           "result_file": str(out_dir / f"result_{index:02d}.json")}
    path = out_dir / f"job_{index:02d}.json"
    path.write_text(json.dumps(job, default=str), encoding="utf-8")
    return path


def new_benchmark_dir(project: Project, name: str) -> Path:
    from visionlab.core.paths import slugify, unique_path

    d = unique_path(project.benchmarks_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{slugify(name, 'benchmark')}")
    d.mkdir(parents=True)
    return d


def run_benchmark_blocking(project: Project, cfg: BenchmarkConfig, on_event: Any = None) -> list[dict[str, Any]]:
    """Synchronous runner (CLI / tests). The UI uses the same jobs through its own process manager."""
    from visionlab.training.process import WorkerProcess

    material = [] if cfg.source == "video" else build_test_material(project, cfg.source, cfg.max_images)
    out_dir = new_benchmark_dir(project, cfg.name)
    results = []
    for i, spec in enumerate(cfg.models):
        job = write_job(project, cfg, spec, material, out_dir, i)
        proc = WorkerProcess("visionlab.benchmarking.worker", [str(job)], on_event=on_event)
        proc.start()
        proc.wait()
        rf = Path(json.loads(job.read_text(encoding="utf-8"))["result_file"])
        if rf.exists():
            results.append(json.loads(rf.read_text(encoding="utf-8")))
        else:
            results.append({"spec": spec, "error": "benchmark worker produced no result"})
    project.save_benchmark(cfg.name, cfg.to_dict(), results)
    return results
