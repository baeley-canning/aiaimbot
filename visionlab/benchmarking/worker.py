"""Benchmark worker: ``python -m visionlab.benchmarking.worker <job.json>`` (one model per process)."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np


class _PeakVRAM:
    """Samples system-wide used VRAM in a background thread to capture the inference peak."""

    def __init__(self) -> None:
        from visionlab.hardware.gpu import GPUMonitor

        self.mon = GPUMonitor()
        s = self.mon.sample()
        self.baseline = s.memory_used_mb if s else 0.0
        self.peak = self.baseline
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop:
            s = self.mon.sample()
            if s:
                self.peak = max(self.peak, s.memory_used_mb)
            time.sleep(0.05)

    def __enter__(self) -> "_PeakVRAM":
        self._t.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop = True
        self._t.join(1)


def _weights_size_mb(spec: dict[str, Any], adapter: Any) -> float | None:
    from visionlab.core.settings import get_settings

    path = spec.get("weights")
    if not path:
        v = adapter.info.variant(spec.get("variant"))
        pw = v.pretrained_weights
        if pw and (get_settings().model_cache_dir / pw).exists():
            path = str(get_settings().model_cache_dir / pw)
    if path and Path(path).exists():
        return round(Path(path).stat().st_size / 1024**2, 2)
    return None


def run(job: dict[str, Any], emit: Any) -> dict[str, Any]:
    import cv2

    from visionlab.benchmarking.evaluator import GroundTruth, evaluate
    from visionlab.core.project import read_image
    from visionlab.models.manager import ModelSpec, get_model_manager

    cfg = job["config"]
    spec = ModelSpec.from_dict(job["spec"])
    material = job["material"]
    result: dict[str, Any] = {"spec": job["spec"], "name": spec.display_name, "runs": []}
    with _PeakVRAM() as vram:
        t0 = time.perf_counter()
        adapter = get_model_manager().acquire(spec, device=cfg["device"], precision=cfg["precision"])
        result["load_time_s"] = round(time.perf_counter() - t0, 2)
        result["backend"] = adapter.backend()
        result["device"] = adapter.device
        result["file_size_mb"] = _weights_size_mb(job["spec"], adapter)
        result["vram_after_load_mb"] = round(vram.peak - vram.baseline, 1)
        emit("status", message=f"loaded {spec.display_name} on {adapter.backend()}")
        if cfg["source"] == "video":
            cap = cv2.VideoCapture(cfg["video_path"])
            frames = []
            while len(frames) < cfg["max_frames"]:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            cap.release()
            images = frames
            gts = None
        else:
            images = [read_image(m["path"]) for m in material]
            gts = [GroundTruth(np.array(m["boxes"], np.float32).reshape(-1, 4), list(m["labels"])) for m in material]
        if not images:
            raise RuntimeError("No benchmark images or frames available")
        # None / 0 = the model's own native resolution (differs per architecture)
        resolutions = list(dict.fromkeys(int(r or adapter.imgsz or 640) for r in (cfg["resolutions"] or [None])))
        for ri, imgsz in enumerate(resolutions):
            for _ in range(cfg["warmup"]):
                adapter.predict(images[0], conf=cfg["conf"], imgsz=imgsz)
            lat: list[float] = []
            preds = []
            eval_conf = cfg["eval_conf"] if gts is not None else cfg["conf"]
            for i, img in enumerate(images):
                t = time.perf_counter()
                det = adapter.predict(img, conf=eval_conf, imgsz=imgsz)
                lat.append((time.perf_counter() - t) * 1000)
                preds.append(det)
                if i % 20 == 0:
                    emit("progress", done=ri * len(images) + i + 1, total=len(images) * len(resolutions))
            arr = np.array(lat)
            run_res: dict[str, Any] = {
                "imgsz": imgsz, "images": len(images),
                "latency_ms_mean": round(float(arr.mean()), 2), "latency_ms_p50": round(float(np.percentile(arr, 50)), 2),
                "latency_ms_p95": round(float(np.percentile(arr, 95)), 2), "fps": round(1000.0 / float(arr.mean()), 1),
                "detections_per_image": round(float(np.mean([len(p.filter(cfg["conf"])) for p in preds])), 2),
            }
            if gts is not None:
                ev = evaluate(gts, preds, adapter.class_names, conf_threshold=cfg["conf"])
                run_res.update({"map50": ev.map50, "map50_95": ev.map50_95, "map75": ev.map75, "precision": ev.precision,
                                "recall": ev.recall, "f1": ev.f1, "per_class": ev.per_class, "n_gt": ev.n_gt})
            result["runs"].append(run_res)
            emit("run", run=run_res)
        result["vram_peak_mb"] = round(vram.peak - vram.baseline, 1)
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            result["torch_max_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    except Exception:
        pass
    get_model_manager().release_all()
    return result


def main(argv: list[str]) -> int:
    from visionlab.training.protocol import EventWriter

    job_path = Path(argv[1])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    writer = EventWriter()
    emit = writer.emit
    emit("status", message="benchmark worker started", pid=os.getpid())
    try:
        result = run(job, emit)
        Path(job["result_file"]).write_text(json.dumps(result, default=str), encoding="utf-8")
        emit("result", result=result)
        return 0
    except BaseException as exc:  # noqa: BLE001
        from visionlab.training.worker import explain_failure

        result = {"spec": job["spec"], "error": f"{type(exc).__name__}: {exc}", "explanation": explain_failure(exc),
                  "traceback": traceback.format_exc()}
        Path(job["result_file"]).write_text(json.dumps(result, default=str), encoding="utf-8")
        emit("error", **result)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
