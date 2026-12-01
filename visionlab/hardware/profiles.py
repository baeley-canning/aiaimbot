"""Performance profiles (loaded from configs/performance_profiles.yaml with built-in fallbacks)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from functools import lru_cache

import yaml

from visionlab.core.paths import CONFIGS_DIR

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PerformanceProfile:
    key: str
    label: str
    description: str
    vram_fraction: float = 0.75
    imgsz_scale: float = 1.0
    prefer_variant: str = "small"
    inference_precision: str = "fp16"
    amp: bool = True
    workers_fraction: float = 0.5
    cache_images: bool = False
    epochs: int = 100


_BUILTIN = {
    "maximum_accuracy": PerformanceProfile("maximum_accuracy", "Maximum accuracy", "Larger variant/resolution, FP32 inference.",
                                           0.85, 1.25, "small", "fp32", True, 0.5, True, 150),
    "balanced": PerformanceProfile("balanced", "Balanced", "Native resolution, mixed precision.", 0.75, 1.0, "small", "fp16",
                                   True, 0.5, False, 100),
    "maximum_performance": PerformanceProfile("maximum_performance", "Maximum performance", "Nano variant, reduced resolution.",
                                              0.8, 0.8, "nano", "fp16", True, 0.5, False, 80),
    "low_memory": PerformanceProfile("low_memory", "Low memory", "Small batches, nano variant.", 0.4, 0.75, "nano", "fp16",
                                     True, 0.15, False, 80),
}


@lru_cache(maxsize=1)
def load_profiles() -> dict[str, PerformanceProfile]:
    path = CONFIGS_DIR / "performance_profiles.yaml"
    profiles = dict(_BUILTIN)
    if not path.exists():
        return profiles
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        log.warning("Could not parse %s (%s); using built-in profiles", path, exc)
        return profiles
    allowed = {f.name for f in fields(PerformanceProfile)} - {"key"}
    for key, values in raw.items():
        if not isinstance(values, dict):
            continue
        base = profiles.get(key, _BUILTIN["balanced"])
        merged = {f.name: getattr(base, f.name) for f in fields(PerformanceProfile)}
        merged.update({k: v for k, v in values.items() if k in allowed})
        merged["key"] = key
        profiles[key] = PerformanceProfile(**merged)
    return profiles


def get_profile(key: str | None) -> PerformanceProfile:
    profiles = load_profiles()
    return profiles.get(key or "balanced", profiles["balanced"])
