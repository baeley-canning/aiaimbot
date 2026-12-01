"""Well-known filesystem locations used by VisionLab."""
from __future__ import annotations

import os
import re
from pathlib import Path

APP_NAME = "VisionLab"
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_ROOT.parent
CONFIGS_DIR = REPO_ROOT / "configs"
ASSETS_DIR = REPO_ROOT / "assets"
DOCS_DIR = REPO_ROOT / "docs"


def user_config_dir() -> Path:
    """Per-user configuration directory (settings.json, logs). Never inside the repo."""
    override = os.environ.get("VISIONLAB_CONFIG_DIR")
    if override:
        path = Path(override)
    else:
        appdata = os.environ.get("APPDATA")
        path = Path(appdata) / APP_NAME if appdata else Path.home() / ".visionlab"
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    path = user_config_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_data_root() -> Path:
    """Default root for projects, model cache and exports.

    Defaults to ``%USERPROFILE%\\VisionLabData`` - deliberately *outside* OneDrive-synced folders such as
    the Desktop, because datasets and weights are large and change constantly during training.
    """
    override = os.environ.get("VISIONLAB_DATA_ROOT")
    return Path(override) if override else Path.home() / "VisionLabData"


_SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")


def slugify(name: str, fallback: str = "item") -> str:
    slug = _SLUG_RE.sub("_", name.strip()).strip("_").lower()
    return slug[:60].strip("_") or fallback


def unique_path(path: Path) -> Path:
    """Return ``path`` or ``path_2``, ``path_3``... so that nothing is ever overwritten."""
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    i = 2
    while True:
        candidate = path.with_name(f"{stem}_{i}{suffix}")
        if not candidate.exists():
            return candidate
        i += 1
