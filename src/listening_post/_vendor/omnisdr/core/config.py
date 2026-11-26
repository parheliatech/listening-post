from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppPaths:
    base_dir: Path
    data_dir: Path
    db_path: Path
    recordings_dir: Path


def get_resource_path(relative_path: str) -> Path:
    """Resuelve recursos empaquetados (PyInstaller _MEIPASS) o desde el código fuente."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / relative_path
        if candidate.exists():
            return candidate
    project_root = Path(__file__).resolve().parent.parent
    return project_root / relative_path


def get_app_paths() -> AppPaths:
    base = Path.cwd()
    data = base / "data"
    recordings = base / "recordings"
    data.mkdir(parents=True, exist_ok=True)
    recordings.mkdir(parents=True, exist_ok=True)
    return AppPaths(
        base_dir=base,
        data_dir=data,
        db_path=data / "omnisdr_directory.db",
        recordings_dir=recordings,
    )
