"""Adapter registry with built-in adapters and drop-in plugin discovery.

Plugins: any ``*.py`` file in ``<repo>/plugins`` or ``<data_root>/plugins`` is imported at start-up. A plugin
registers its adapter with the :func:`register` decorator exactly like the built-ins - no other VisionLab code
needs to change.
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from visionlab.models.base import DetectorAdapter

log = logging.getLogger(__name__)

_REGISTRY: dict[str, type["DetectorAdapter"]] = {}
_BUILTINS = (
    "visionlab.models.adapters.ultralytics_yolo",
    "visionlab.models.adapters.rfdetr_adapter",
    "visionlab.models.adapters.grounding_dino",
    "visionlab.models.adapters.florence2",
    "visionlab.models.adapters.onnx_runtime",
)
_loaded = False
plugin_errors: dict[str, str] = {}


def register(cls: type["DetectorAdapter"]) -> type["DetectorAdapter"]:
    key = cls.info.key
    if key in _REGISTRY and _REGISTRY[key] is not cls:
        log.warning("Adapter key '%s' re-registered by %s", key, cls.__module__)
    _REGISTRY[key] = cls
    return cls


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    for mod in _BUILTINS:
        try:
            importlib.import_module(mod)
        except Exception as exc:  # an adapter must never prevent the app from starting
            log.exception("Failed to import built-in adapter %s", mod)
            plugin_errors[mod] = str(exc)
    load_plugins()


def plugin_dirs() -> list[Path]:
    from visionlab.core.paths import REPO_ROOT
    from visionlab.core.settings import get_settings

    dirs = [REPO_ROOT / "plugins"]
    try:
        dirs.append(get_settings().data_root_path / "plugins")
    except Exception:
        pass
    return dirs


def load_plugins(dirs: list[Path] | None = None) -> None:
    for d in dirs or plugin_dirs():
        if not d.is_dir():
            continue
        for file in sorted(d.glob("*.py")):
            if file.name.startswith("_"):
                continue
            name = f"visionlab_plugin_{file.stem}"
            if name in sys.modules:
                continue
            try:
                spec = importlib.util.spec_from_file_location(name, file)
                assert spec and spec.loader
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                log.info("Loaded plugin %s", file)
            except Exception as exc:
                log.exception("Plugin %s failed to load", file)
                plugin_errors[str(file)] = str(exc)


def list_adapters() -> list[type["DetectorAdapter"]]:
    _ensure_loaded()
    return list(_REGISTRY.values())


def get_adapter_class(key: str) -> type["DetectorAdapter"]:
    _ensure_loaded()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown model architecture '{key}'. Registered: {', '.join(_REGISTRY)}")
    return _REGISTRY[key]


def create_adapter(key: str) -> "DetectorAdapter":
    return get_adapter_class(key)()


def guess_architecture(weights: str) -> str | None:
    """Infer the adapter for an imported weights file."""
    suffix = Path(weights).suffix.lower()
    name = Path(weights).name.lower()
    if suffix == ".onnx":
        return "onnx"
    if suffix == ".engine":
        return "yolo26"
    if suffix == ".pth" or "rf-detr" in name or "rfdetr" in name or suffix == ".ckpt":
        return "rfdetr"
    if suffix == ".pt":
        return "yolo26"
    return None
