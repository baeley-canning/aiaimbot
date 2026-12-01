"""VRAM-aware training recommendations.

Memory model: ``base + per_image * batch * (imgsz / native)^2`` MB (AMP). The per-variant constants live in
each adapter's :class:`VariantInfo` and were calibrated by measuring peak reserved memory during real
training runs on an RTX 5060 8 GB (see docs/PERFORMANCE.md). Free VRAM is read system-wide via NVML so
games, browsers and Discord already holding memory are accounted for.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any

from visionlab.hardware.profiles import PerformanceProfile, get_profile
from visionlab.models.base import VariantInfo
from visionlab.models.registry import get_adapter_class

RESERVE_MB = 600  # headroom for CUDA context, fragmentation and the display


@dataclass
class Recommendation:
    architecture: str
    variant: str
    imgsz: int
    batch: int
    grad_accum_steps: int
    amp: bool
    workers: int
    epochs: int
    patience: int
    cache_images: bool
    est_vram_mb: float
    free_vram_mb: float | None
    profile: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_train_vram(variant: VariantInfo, imgsz: int, batch: int, amp: bool = True) -> float:
    scale = (imgsz / max(1, variant.native_imgsz)) ** 2
    per = variant.train_mem_per_image_mb * scale * (1.0 if amp else 1.7)
    return variant.train_mem_base_mb + per * batch


def round_imgsz(value: float, multiple: int) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def recommend(
    architecture: str,
    variant: str | None = None,
    profile: str | PerformanceProfile | None = None,
    free_vram_mb: float | None = None,
    n_images: int | None = None,
    cpu_threads: int | None = None,
    device: str = "cuda:0",
) -> Recommendation:
    cls = get_adapter_class(architecture)
    prof = profile if isinstance(profile, PerformanceProfile) else get_profile(profile)
    keys = [v.key for v in cls.info.variants]
    if variant is None:
        variant = prof.prefer_variant if prof.prefer_variant in keys else (
            "n" if prof.prefer_variant == "nano" and "n" in keys else
            "s" if prof.prefer_variant == "small" and "s" in keys else cls.info.default_variant or keys[0]
        )
    v = cls.info.variant(variant)
    notes: list[str] = []
    imgsz = round_imgsz(v.native_imgsz * prof.imgsz_scale, v.imgsz_multiple)
    cpu = device == "cpu"
    if free_vram_mb is None and not cpu:
        from visionlab.hardware.gpu import free_vram_mb as _free

        free_vram_mb = _free()
    if cpu or free_vram_mb is None:
        batch = 4
        notes.append("No CUDA GPU available: training on the CPU will be slow; consider a nano variant.")
        amp = False
    else:
        budget = free_vram_mb * prof.vram_fraction - RESERVE_MB
        amp = prof.amp
        batch = 0
        for b in (64, 48, 32, 24, 16, 12, 8, 6, 4, 2, 1):
            if estimate_train_vram(v, imgsz, b, amp) <= budget:
                batch = b
                break
        while batch == 0 and imgsz > 256:
            imgsz = round_imgsz(imgsz * 0.8, v.imgsz_multiple)
            if estimate_train_vram(v, imgsz, 1, amp) <= budget:
                batch = 1
                notes.append(f"Free VRAM is low; resolution reduced to {imgsz}px.")
        if batch == 0:
            batch = 1
            notes.append("Very little free VRAM: close other GPU applications before training.")
        if free_vram_mb < 2500:
            notes.append(f"Only {free_vram_mb:.0f} MB VRAM free - games, browsers or Discord may be holding GPU memory.")
    if n_images:
        batch = max(1, min(batch, n_images))
        if n_images < 100:
            notes.append(f"Small dataset ({n_images} images): expect noisy metrics; more labelled data helps most.")
    grad_accum = 1
    if architecture == "rfdetr":
        batch = min(batch, 16)
        grad_accum = max(1, 16 // max(batch, 1))
        notes.append(f"RF-DETR: effective batch {batch * grad_accum} via gradient accumulation ({grad_accum} steps).")
    threads = cpu_threads or os.cpu_count() or 4
    workers = max(0, min(8, int(math.floor(threads * prof.workers_fraction))))
    if n_images is not None and n_images < 200:
        workers = min(workers, 2)  # worker start-up on Windows costs more than it saves on tiny datasets
    epochs = prof.epochs
    if n_images is not None and n_images < 300:
        epochs = max(epochs, 120)
    patience = max(15, epochs // 5)
    est = estimate_train_vram(v, imgsz, batch, amp)
    if imgsz != v.native_imgsz:
        notes.append(f"Profile '{prof.label}' uses {imgsz}px (native {v.native_imgsz}px).")
    return Recommendation(architecture, v.key, imgsz, batch, grad_accum, amp, workers, epochs, patience,
                          prof.cache_images, round(est), free_vram_mb, prof.key, notes)
