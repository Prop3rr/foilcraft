"""Background batch XFOIL polar generation for Foilcraft.

The worker runs on a dedicated :class:`QThread`, opens its own SQLite
connection (SQLite connections are thread-affine) and writes each computed
polar with :func:`src.db.save_polar`.  Progress and the final summary are
reported through Qt signals so the main window can drive a cancellable
:class:`QProgressDialog` without blocking the UI.

Only PySide6's ``QtCore`` and the existing pure-Python/Numpy modules are used;
no extra third-party dependency is required.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from src import db
from src.geometry import normalized_from_selig
from src.polars import XfoilSettings, run_xfoil_polar

__all__ = ["BatchPolarWorker"]


class BatchPolarWorker(QThread):
    """Compute one Type-1 XFOIL polar for every airfoil id that has none.

    Signals
    -------
    progress(done, total, name)
        Emitted before and after each airfoil; ``done`` is the number of
        airfoils already finished.
    batch_finished(computed, failed, cancelled, failure_messages)
        Emitted once when the loop ends (after cancellation as well).
    """

    progress = Signal(int, int, str)
    batch_finished = Signal(int, int, bool, object)

    def __init__(
        self,
        db_path: str | Path,
        airfoil_ids: list[int],
        xfoil_exe: str | Path,
        settings: XfoilSettings,
        *,
        reynolds: float = 200_000.0,
        alpha_start: float = -8.0,
        alpha_end: float = 13.0,
        alpha_step: float = 0.5,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.db_path = Path(db_path)
        self.airfoil_ids = [int(v) for v in airfoil_ids]
        self.xfoil_exe = Path(xfoil_exe)
        self.settings = settings
        self.reynolds = float(reynolds)
        self.alpha_start = float(alpha_start)
        self.alpha_end = float(alpha_end)
        self.alpha_step = float(alpha_step)

    def run(self) -> None:  # noqa: D401 (Qt override)
        total = len(self.airfoil_ids)
        computed = 0
        failures: list[str] = []
        cancelled = False
        conn: sqlite3.Connection | None = None
        try:
            conn = db.connect(self.db_path)
            for index, airfoil_id in enumerate(self.airfoil_ids):
                if self.isInterruptionRequested():
                    cancelled = True
                    break
                summary = db.get_airfoil(conn, airfoil_id)
                if summary is None:
                    failures.append(f"id {airfoil_id}: airfoil no longer exists")
                    self.progress.emit(index + 1, total, str(airfoil_id))
                    continue
                name = summary.name
                self.progress.emit(index, total, name)
                try:
                    geom = normalized_from_selig(db.load_coordinates(conn, airfoil_id))
                    res = run_xfoil_polar(
                        self.xfoil_exe,
                        geom,
                        reynolds=self.reynolds,
                        mach=float(self.settings.mach),
                        ncrit=float(self.settings.ncrit),
                        alpha_start=self.alpha_start,
                        alpha_end=self.alpha_end,
                        alpha_step=self.alpha_step,
                        polar_type=1,
                        iterations=int(max(self.settings.iterations, 10)),
                        timeout_s=float(self.settings.timeout_s),
                        airfoil_name=name,
                        vacc=(
                            float(self.settings.vacc)
                            if float(self.settings.vacc) > 0
                            else None
                        ),
                    )
                    db.save_polar(
                        conn,
                        airfoil_id,
                        res.polar.name,
                        res.polar.points,
                        source="xfoil",
                        polar_type=1,
                        reynolds=self.reynolds,
                        mach=float(self.settings.mach),
                        ncrit=float(self.settings.ncrit),
                        note=(
                            "Batch-generated polar "
                            f"(Re {self.reynolds:,.0f}, alpha "
                            f"{self.alpha_start:g}..{self.alpha_end:g} "
                            f"step {self.alpha_step:g})"
                        ),
                        is_custom=True,
                        created_utc=res.polar.created_utc,
                    )
                    computed += 1
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{name}: {exc}")
                self.progress.emit(index + 1, total, name)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"Database error: {exc}")
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
        self.batch_finished.emit(computed, len(failures), cancelled, failures)
