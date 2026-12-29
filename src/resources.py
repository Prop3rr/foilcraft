"""Runtime resource path helpers (source checkout and PyInstaller frozen bundle)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

__all__ = [
    "is_frozen",
    "project_root",
    "bundle_dir",
    "resource_path",
    "runtime_data_dir",
    "runtime_db_path",
    "exports_dir",
    "samples_dir",
    "xfoil_exe_path",
    "xfoil_settings_path",
]


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def project_root() -> Path:
    """Source checkout root (parent of ``src/``)."""
    return Path(__file__).resolve().parent.parent


def bundle_dir() -> Path:
    """Directory containing bundled read-only resources (``sys._MEIPASS`` when frozen)."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return project_root()


def resource_path(*parts: str) -> Path:
    return bundle_dir().joinpath(*parts)


def _exe_dir() -> Path:
    return Path(sys.executable).resolve().parent


def runtime_data_dir() -> Path:
    """Writable data directory.

    * Source run: ``<project>/data``
    * Frozen run: ``%LOCALAPPDATA%/Foilcraft/data`` on Windows (or
      ``~/.local/share/Foilcraft/data`` elsewhere), so the distributed
      application is a single ``Foilcraft.exe`` file and custom airfoils,
      polars, settings and exports still persist between runs.
    """
    if is_frozen():
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else (Path.home() / ".local" / "share")
        d = base / "Foilcraft" / "data"
    else:
        d = project_root() / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def runtime_db_path() -> Path:
    """Return the writable SQLite database path, copying the bundled DB on first frozen run."""
    target = runtime_data_dir() / "airfoils.db"
    if is_frozen() and not target.exists():
        bundled = resource_path("data", "airfoils.db")
        if bundled.exists():
            try:
                if bundled.resolve() != target.resolve():
                    shutil.copy2(bundled, target)
            except OSError:
                pass
    return target


def exports_dir() -> Path:
    d = runtime_data_dir() / "exports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def samples_dir() -> Path:
    bundled = resource_path("data", "samples")
    if bundled.exists():
        return bundled
    return runtime_data_dir()


def xfoil_exe_path() -> Path | None:
    """Locate ``Xfoil.exe`` in source layout or frozen bundle; ``None`` if absent."""
    candidates: list[Path] = []
    if is_frozen():
        candidates += [
            resource_path("Xfoil.exe"),
            resource_path("bin", "Xfoil.exe"),
            _exe_dir() / "Xfoil.exe",
            _exe_dir() / "bin" / "Xfoil.exe",
        ]
    else:
        candidates += [
            project_root() / "bin" / "Xfoil.exe",
            project_root() / "Xfoil.exe",
        ]
    for c in candidates:
        if c.exists():
            return c
    return None


def xfoil_settings_path() -> Path:
    return runtime_data_dir() / "xfoil_settings.json"
