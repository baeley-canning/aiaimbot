"""Persistent application settings (JSON in the user config directory)."""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from visionlab.core.paths import default_data_root, user_config_dir

log = logging.getLogger(__name__)


@dataclass
class AppSettings:
    data_root: str = field(default_factory=lambda: str(default_data_root()))
    performance_profile: str = "balanced"
    device: str = "auto"  # auto | cuda:0 | cpu
    inference_precision: str = "auto"  # auto (from profile) | fp16 | fp32
    keep_multiple_models: bool = False
    recent_projects: list[str] = field(default_factory=list)
    last_project: str | None = None
    api_host: str = "127.0.0.1"
    api_port: int = 8765
    groundtruth_port: int = 9876
    hf_cache_dir: str | None = None
    log_level: str = "INFO"
    window_geometry: str | None = None
    annotation_autosave: bool = True
    detection_history_limit: int = 200

    # ------------------------------------------------------------------ paths
    @property
    def data_root_path(self) -> Path:
        p = Path(self.data_root)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def projects_dir(self) -> Path:
        p = self.data_root_path / "projects"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def model_cache_dir(self) -> Path:
        p = self.data_root_path / "model_cache"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def backups_dir(self) -> Path:
        p = self.data_root_path / "backups"
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ------------------------------------------------------------------ persistence
    @staticmethod
    def default_path() -> Path:
        return user_config_dir() / "settings.json"

    @classmethod
    def load(cls, path: Path | None = None) -> "AppSettings":
        path = path or cls.default_path()
        if not path.exists():
            return cls()
        try:
            raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Could not read settings (%s); using defaults", exc)
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self, path: Path | None = None) -> None:
        path = path or self.default_path()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(path)

    def add_recent_project(self, project_path: str) -> None:
        project_path = str(Path(project_path))
        self.recent_projects = [p for p in self.recent_projects if Path(p) != Path(project_path)]
        self.recent_projects.insert(0, project_path)
        self.recent_projects = self.recent_projects[:15]
        self.last_project = project_path


_settings: AppSettings | None = None
_lock = threading.Lock()


def get_settings() -> AppSettings:
    global _settings
    with _lock:
        if _settings is None:
            _settings = AppSettings.load()
        return _settings


def set_settings(settings: AppSettings) -> None:
    """Replace the global settings object (used by tests)."""
    global _settings
    with _lock:
        _settings = settings
