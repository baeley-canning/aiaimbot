"""Training worker entry point: ``python -m visionlab.training.worker <job.json>``.

Runs in its own process so the UI never blocks, a crash cannot take the application down and all GPU memory
is returned to the system when training ends.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any


def explain_failure(exc: BaseException) -> str:
    """Translate common failure modes into actionable advice."""
    from visionlab.hardware.gpu import is_oom_error

    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if is_oom_error(exc):
        return ("The GPU ran out of memory. Halve the batch size, lower the image resolution or choose a smaller "
                "variant, and close games/browsers holding VRAM. 'Recommend settings' sizes the batch from the VRAM "
                "that is free right now.")
    if isinstance(exc, ModuleNotFoundError):
        return f"A required Python package is missing ({exc.name}). Re-run scripts\\install.ps1."
    if "no kernel image" in low or "sm_120" in low or "not compatible with the current pytorch" in low:
        return ("PyTorch has no CUDA kernels for this GPU. RTX 50-series cards need a PyTorch build with CUDA >= 12.8 "
                "(scripts\\install.ps1 installs one).")
    if "dataloader worker" in low or "broken pipe" in low or "paging file" in low or "winerror 1455" in low:
        return ("A data-loading worker crashed. On Windows this is usually memory pressure: reduce 'Workers' to 0-2 "
                "or disable RAM caching.")
    if isinstance(exc, FileNotFoundError):
        return f"A required file was not found: {exc.filename or exc}. The dataset snapshot may have been deleted."
    if "label" in low and ("class" in low or "index" in low):
        return "The dataset labels are inconsistent with the class list. Run 'Validate annotations' in the Dataset Manager."
    if "nan" in low and "loss" in low:
        return "Training diverged (NaN loss). Lower the learning rate or disable mixed precision."
    return text


class _Reporter:
    def __init__(self, writer: Any) -> None:
        self.w = writer

    def status(self, message: str) -> None:
        self.w.emit("status", message=message)

    def log(self, message: str) -> None:
        self.w.emit("log", message=message)

    def batch(self, epoch: int, epochs: int, batch: int, batches: int, loss: float | None = None) -> None:
        self.w.emit("batch", epoch=epoch, epochs=epochs, batch=batch, batches=batches, loss=loss)

    def epoch(self, epoch: int, epochs: int, metrics: dict[str, float]) -> None:
        self.w.emit("epoch", epoch=epoch, epochs=epochs, metrics={k: float(v) for k, v in metrics.items()})

    def checkpoint(self, path: str, kind: str = "last") -> None:
        self.w.emit("checkpoint", path=path, kind=kind)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: python -m visionlab.training.worker <job.json>", file=sys.stderr)
        return 2
    job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    from visionlab.models.base import TrainControl, TrainRequest
    from visionlab.models.registry import create_adapter
    from visionlab.training.protocol import EventWriter

    request = TrainRequest.from_dict(job["request"])
    run_dir = Path(request.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(run_dir / "worker.log", encoding="utf-8"), logging.StreamHandler()])
    writer = EventWriter(run_dir / "events.jsonl")
    control = TrainControl(run_dir / "control")
    control.clear()
    writer.emit("status", message="worker started", pid=os.getpid(), architecture=job["architecture"])
    try:
        adapter = create_adapter(job["architecture"])
        outcome = adapter.train(request, _Reporter(writer), control)
        writer.emit("result", **asdict(outcome))
        return 0
    except BaseException as exc:  # noqa: BLE001 - report every failure to the UI
        tb = traceback.format_exc()
        logging.getLogger("visionlab.training").error(tb)
        writer.emit("error", error=f"{type(exc).__name__}: {exc}", explanation=explain_failure(exc), traceback=tb)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
