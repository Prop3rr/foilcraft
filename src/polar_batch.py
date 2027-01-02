"""Background batch XFOIL polar generation for Foilcraft.

The worker runs on a dedicated :class:`QThread`, opens its own SQLite
connection (SQLite connections are thread-affine) and writes each computed
polar with :func:`src.db.save_polar`.  Progress and the final summary are
reported through Qt signals so the main window can drive a cancellable
:class:`QProgressDialog` without blocking the UI.

A batch may cover several Reynolds numbers per airfoil (the post-import
workflow runs all 20 standard Reynolds numbers from 30,000 to 500,000).

Only PySide6's ``QtCore`` and the existing pure-Python/Numpy modules are used;
no extra third-party dependency is required.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import QThread, Signal

from src import db
from src.geometry import normalized_from_selig
from src.polars import XfoilSettings, run_xfoil_polar

__all__ = ["BatchPolarWorker"]


class BatchPolarWorker(QThread):
    """Compute Type-1 XFOIL polars for airfoil ids across Reynolds numbers.

    Signals
    -------
    progress(done, total, airfoil_name, reynolds)
        Emitted before each polar computation; ``done`` is the number of
        polars already finished and ``total`` is
        ``len(airfoil_ids) * len(reynolds_list)``.
    batch_finished(computed, failed, cancelled, failure_messages)
        Emitted once when the loop ends (after cancellation as well).
    """

    progress = Signal(int, int, str, float)
    batch_finished = Signal(int, int, bool, object)

    def __init__(
        self,
        db_path: str | Path,
        airfoil_ids: list[int],
        xfoil_exe: str | Path,
        settings: XfoilSettings,
        *,
        reynolds: float | None = None,
        reynolds_list: Sequence[float] | None = None,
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
        if reynolds_list is not None:
            values = [float(v) for v in reynolds_list]
        else:
            values = [float(reynolds if reynolds is not None else 200_000.0)]
        if not values:
            raise ValueError("reynolds_list must contain at least one Reynolds number")
        if any((not (v > 0.0)) for v in values):
            raise ValueError("every Reynolds number must be > 0")
        self.reynolds_list = values
        self.alpha_start = float(alpha_start)
        self.alpha_end = float(alpha_end)
        self.alpha_step = float(alpha_step)

    def run(self) -> None:  # noqa: D401 (Qt override)
        total = len(self.airfoil_ids) * len(self.reynolds_list)
        computed = 0
        failures: list[str] = []
        cancelled = False
        done = 0
        conn: sqlite3.Connection | None = None
        try:
            conn = db.connect(self.db_path)
            stop = False
            for airfoil_id in self.airfoil_ids:
                if stop or self.isInterruptionRequested():
                    cancelled = True
                    break
                summary = db.get_airfoil(conn, airfoil_id)
                if summary is None:
                    failures.append(f"id {airfoil_id}: airfoil no longer exists")
                    done += len(self.reynolds_list)
                    continue
                name = summary.name
                try:
                    geom = normalized_from_selig(db.load_coordinates(conn, airfoil_id))
                except Exception as exc:  # noqa: BLE001
                    for re_value in self.reynolds_list:
                        failures.append(f"{name} at Re {re_value:,.0f}: {exc}")
                    done += len(self.reynolds_list)
                    continue
                for re_value in self.reynolds_list:
                    if self.isInterruptionRequested():
                        cancelled = True
                        stop = True
                        break
                    self.progress.emit(done, total, name, float(re_value))
                    try:
                        res = run_xfoil_polar(
                            self.xfoil_exe,
                            geom,
                            reynolds=float(re_value),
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
                            reynolds=float(re_value),
                            mach=float(self.settings.mach),
                            ncrit=float(self.settings.ncrit),
                            note=(
                                "Batch-generated polar "
                                f"(Re {float(re_value):,.0f}, alpha "
                                f"{self.alpha_start:g}..{self.alpha_end:g} "
                                f"step {self.alpha_step:g})"
                            ),
                            is_custom=True,
                            created_utc=res.polar.created_utc,
                        )
                        computed += 1
                    except Exception as exc:  # noqa: BLE001
                        failures.append(f"{name} at Re {float(re_value):,.0f}: {exc}")
                    done += 1
                if stop:
                    break
        except Exception as exc:  # noqa: BLE001
            failures.append(f"Database error: {exc}")
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
        self.batch_finished.emit(computed, len(failures), cancelled, failures)
