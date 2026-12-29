"""Phase 3C Polars Suite GUI (Qt + pyqtgraph) — wired to all seven Polars menu items.

Qt-only layer; parsing, aerodynamic metrics, XFoil runner and settings live in
:mod:`src.polars`, persistence in :mod:`src.db`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QBrush, QColor, QFont  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src import db  # noqa: E402
from src.geometry import normalized_from_selig  # noqa: E402
from src.polars import (  # noqa: E402
    Polar,
    XfoilCpResult,
    XfoilError,
    XfoilPolarResult,
    XfoilSettings,
    XfoilTimeoutError,
    default_xfoil_settings,
    export_polars_csv,
    export_polars_pol,
    glide_ratio_points,
    interpolate_point,
    load_xfoil_settings,
    parse_pol_file,
    polar_label,
    run_xfoil_cp,
    run_xfoil_polar,
    save_xfoil_settings,
    xfoil_settings_from_dict,
    xfoil_settings_to_dict,
)
from src.resources import exports_dir, xfoil_exe_path, xfoil_settings_path  # noqa: E402

pg.setConfigOptions(antialias=True, background="w", foreground="#1f2933")

POLAR_PALETTE = [
    "#1d4ed8", "#d92d20", "#059669", "#f79009", "#7c3aed", "#0891b2",
    "#db2777", "#65a30d", "#475569", "#b45309", "#0f766e", "#9333ea",
]
DEFAULT_RE_SUBSET = [30000.0, 60000.0, 90000.0, 120000.0, 150000.0, 250000.0, 400000.0]
MAX_PLOT_POLARS = 40


def _fmt(value, digits: int) -> str:
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def _safe_filename(name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in " -_." else "_" for c in name).strip(" .")
    return cleaned or "polar"


def _small_label(text: str, parent=None) -> QLabel:
    lbl = QLabel(text, parent)
    lbl.setStyleSheet("color: #667085;")
    lbl.setWordWrap(True)
    return lbl


@dataclass
class _ChartCurve:
    polar_id: int | None
    label: str
    color: str
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)


class _ChartPlotWidget(pg.PlotWidget):
    """Plot widget that calls ``on_double_click`` when double-clicked."""

    def __init__(self, on_double_click=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._on_double_click = on_double_click

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if self._on_double_click is not None:
            event.accept()
            self._on_double_click()
            return
        super().mouseDoubleClickEvent(event)


class DetachedPolarChart(QDialog):
    """Popped-out polar chart window (maximized, with minimize/maximize/restore buttons)."""

    def __init__(
        self,
        parent: QWidget | None,
        title: str,
        xlabel: str,
        ylabel: str,
        curves: list[_ChartCurve],
        active_id: int | None = None,
        on_polar_clicked=None,
        x_log: bool = False,
    ) -> None:
        super().__init__(parent)
        self._curves = list(curves)
        self._active_id = active_id
        self._on_polar_clicked = on_polar_clicked
        self._x_log = bool(x_log)
        self._updating_legend = False
        self.setWindowTitle(f"{title} — Polars")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.resize(1280, 860)
        root = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, 1)

        self.plot = pg.PlotWidget(background="w")
        self.plot.setTitle(title, color="#1f2933", size="13pt")
        self.plot.setLabel("bottom", xlabel)
        self.plot.setLabel("left", ylabel)
        self.plot.showGrid(x=True, y=True, alpha=0.22)
        self.plot.hideButtons()
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        splitter.addWidget(self.plot)

        side = QWidget(splitter)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(4, 0, 0, 0)
        sv.addWidget(QLabel("Curves (click to highlight):", side))
        self.legend_list = QListWidget(side)
        self.legend_list.setMinimumWidth(240)
        self.legend_list.currentRowChanged.connect(self._on_legend_row)
        sv.addWidget(self.legend_list, 1)
        hint = QLabel("Use the window buttons to minimize / maximize / restore. The thick line is the selected polar.", side)
        hint.setStyleSheet("color: #667085;")
        hint.setWordWrap(True)
        sv.addWidget(hint)
        splitter.addWidget(side)
        splitter.setSizes([980, 280])
        self._render()

    def _render(self) -> None:
        self.plot.clear()
        self.plot.setLogMode(x=self._x_log, y=False)
        self._updating_legend = True
        self.legend_list.clear()
        active_index = -1
        for i, curve in enumerate(self._curves):
            active = curve.polar_id is not None and curve.polar_id == self._active_id
            width = 4.4 if active else (1.6 if self._active_id is not None else 2.0)
            item = self.plot.plot(curve.x, curve.y, pen=pg.mkPen(curve.color, width=width))
            item.setZValue(20 if active else 5)
            entry = QListWidgetItem(("➤ " if active else "● ") + curve.label)
            entry.setForeground(QBrush(QColor(curve.color)))
            if active:
                f = QFont(entry.font())
                f.setBold(True)
                entry.setFont(f)
                active_index = i
            self.legend_list.addItem(entry)
        if active_index >= 0:
            self.legend_list.setCurrentRow(active_index)
        self._updating_legend = False
        if self._curves:
            self.plot.autoRange()

    def _on_legend_row(self, row: int) -> None:
        if self._updating_legend or row < 0 or row >= len(self._curves):
            return
        if self._on_polar_clicked is not None:
            pid = self._curves[row].polar_id
            if pid is not None:
                self._on_polar_clicked(pid)

    def set_curves(self, curves: list[_ChartCurve], active_id: int | None = None) -> None:
        self._curves = list(curves)
        self._active_id = active_id
        self._render()


# --------------------------------------------------------------------------- #
# Calculate new polar dialog (XFoil.exe runner)
# --------------------------------------------------------------------------- #
class CalculatePolarDialog(QDialog):
    """Run XFoil.exe in a temporary directory to compute and save a new polar."""

    def __init__(
        self,
        parent: QWidget | None,
        conn,
        airfoil_id: int,
        geom,
        *,
        xfoil_exe: str | Path | None = None,
        settings: XfoilSettings | None = None,
        settings_path: str | Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._conn = conn
        self._airfoil_id = int(airfoil_id)
        self._geom = geom
        self._xfoil_exe = Path(xfoil_exe) if xfoil_exe else xfoil_exe_path()
        self._settings_path = Path(settings_path) if settings_path else xfoil_settings_path()
        self._settings = settings or load_xfoil_settings(self._settings_path)
        summary = db.get_airfoil(conn, self._airfoil_id)
        self._airfoil_name = summary.name if summary else f"Airfoil {self._airfoil_id}"
        self.saved_polar_id: int | None = None
        self.saved_polar_ids: list[int] = []
        self.result: XfoilPolarResult | None = None
        self.results: list[XfoilPolarResult] = []
        self.failed_reynolds: list[tuple[float, str]] = []

        self.setWindowTitle(f"Calculate new polar — {self._airfoil_name}")
        self.setMinimumWidth(820)
        root = QVBoxLayout(self)
        title = QLabel(f"Calculate new polar with XFoil — {self._airfoil_name}", self)
        f = QFont(title.font())
        f.setBold(True)
        f.setPointSize(f.pointSize() + 2)
        title.setFont(f)
        root.addWidget(title)
        root.addWidget(_small_label(
            f"Runs the legacy Xfoil.exe in an isolated temporary directory (timeout {self._settings.timeout_s:g} s per Re). "
            "Select up to 20 Reynolds numbers; all selected polars are computed automatically and saved directly "
            "into data/airfoils.db as custom polars.", self
        ))

        form = QFormLayout()
        self.type_combo = QComboBox(self)
        self.type_combo.addItem("TYPE = 1", 1)
        self.type_combo.addItem("TYPE = 2", 2)
        self.type_combo.addItem("TYPE = 3", 3)
        self.type_combo.setCurrentIndex(max(0, min(2, int(self._settings.processing_type) - 1)))
        form.addRow("Polar type:", self.type_combo)

        self.mach_spin = QDoubleSpinBox(self)
        self.mach_spin.setRange(0.0, 0.99)
        self.mach_spin.setDecimals(4)
        self.mach_spin.setSingleStep(0.05)
        self.mach_spin.setValue(float(self._settings.mach))
        form.addRow("Mach number:", self.mach_spin)
        self.ncrit_spin = QDoubleSpinBox(self)
        self.ncrit_spin.setRange(0.0, 30.0)
        self.ncrit_spin.setDecimals(2)
        self.ncrit_spin.setSingleStep(0.5)
        self.ncrit_spin.setValue(float(self._settings.ncrit))
        form.addRow("Ncrit:", self.ncrit_spin)

        self.alpha_start_spin = QDoubleSpinBox(self)
        self.alpha_start_spin.setRange(-30.0, 30.0)
        self.alpha_start_spin.setDecimals(2)
        self.alpha_start_spin.setSingleStep(0.5)
        self.alpha_start_spin.setValue(-8.0)
        self.alpha_start_spin.setSuffix(" °")
        self.alpha_end_spin = QDoubleSpinBox(self)
        self.alpha_end_spin.setRange(-30.0, 30.0)
        self.alpha_end_spin.setDecimals(2)
        self.alpha_end_spin.setSingleStep(0.5)
        self.alpha_end_spin.setValue(13.0)
        self.alpha_end_spin.setSuffix(" °")
        self.alpha_step_spin = QDoubleSpinBox(self)
        self.alpha_step_spin.setRange(0.05, 5.0)
        self.alpha_step_spin.setDecimals(2)
        self.alpha_step_spin.setSingleStep(0.05)
        self.alpha_step_spin.setValue(0.5)
        self.alpha_step_spin.setSuffix(" °")
        form.addRow("Alpha start:", self.alpha_start_spin)
        form.addRow("Alpha end:", self.alpha_end_spin)
        form.addRow("Alpha step:", self.alpha_step_spin)

        self.iter_spin = QSpinBox(self)
        self.iter_spin.setRange(1, 1000)
        self.iter_spin.setValue(int(max(self._settings.iterations, 10)))
        form.addRow("Iterations limit:", self.iter_spin)
        root.addLayout(form)

        # --- Reynolds number analysis: up to 20 selectable Re values ---
        self.STANDARD_RE = [
            30000.0, 40000.0, 50000.0, 60000.0, 70000.0,
            80000.0, 90000.0, 100000.0, 110000.0, 120000.0,
            130000.0, 140000.0, 150000.0, 170000.0, 200000.0,
            250000.0, 300000.0, 350000.0, 400000.0, 500000.0,
        ]
        re_box = QGroupBox("Reynolds number analysis (up to 20, computed automatically)", self)
        re_grid = QGridLayout(re_box)
        re_grid.setHorizontalSpacing(10)
        re_grid.setVerticalSpacing(4)
        self.re_checks: list[QCheckBox] = []
        self.re_spins: list[QDoubleSpinBox] = []
        for idx, value in enumerate(self.STANDARD_RE):
            cell = QWidget(re_box)
            ch = QHBoxLayout(cell)
            ch.setContentsMargins(0, 0, 0, 0)
            ch.setSpacing(3)
            chk = QCheckBox(cell)
            chk.setToolTip("Check to compute this Reynolds number")
            spin = QDoubleSpinBox(cell)
            spin.setRange(100.0, 1.0e8)
            spin.setDecimals(0)
            spin.setSingleStep(5000.0)
            spin.setValue(value)
            spin.setMinimumWidth(96)
            spin.setToolTip("Reynolds number value (editable for custom Re)")
            chk.toggled.connect(self._update_re_count)
            ch.addWidget(chk)
            ch.addWidget(spin)
            re_grid.addWidget(cell, idx // 4, idx % 4)
            self.re_checks.append(chk)
            self.re_spins.append(spin)
        self.re_checks[self.STANDARD_RE.index(100000.0)].setChecked(True)
        re_actions = QHBoxLayout()
        self.re_count_label = QLabel("", re_box)
        self.re_count_label.setStyleSheet("font-weight: 600;")
        re_actions.addWidget(self.re_count_label)
        re_actions.addStretch(1)
        self.btn_re_all = QPushButton("Select all", re_box)
        self.btn_re_all.clicked.connect(self._select_all_re)
        self.btn_re_none = QPushButton("Unselect all", re_box)
        self.btn_re_none.clicked.connect(self._unselect_all_re)
        re_actions.addWidget(self.btn_re_all)
        re_actions.addWidget(self.btn_re_none)
        re_grid.addLayout(re_actions, 5, 0, 1, 4)
        root.addWidget(re_box)

        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #1d4ed8;")
        root.addWidget(self.status_label)
        if self._xfoil_exe is None or not Path(self._xfoil_exe).exists():
            self.status_label.setStyleSheet("color: #b42318;")
            self.status_label.setText("Xfoil.exe was not found (expected in bin/ or bundled with Foilcraft).")

        row = QHBoxLayout()
        row.addStretch(1)
        self.calc_btn = QPushButton("Calculate", self)
        self.calc_btn.setDefault(True)
        self.calc_btn.setEnabled(bool(self._xfoil_exe and Path(self._xfoil_exe).exists()))
        self.calc_btn.clicked.connect(self._on_calculate)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        row.addWidget(self.calc_btn)
        row.addWidget(cancel_btn)
        root.addLayout(row)
        self._update_re_count()

    # ---------------------------------------------------- Reynolds list --
    def _selected_reynolds(self) -> list[float]:
        values = [
            float(spin.value())
            for chk, spin in zip(self.re_checks, self.re_spins)
            if chk.isChecked()
        ]
        return sorted(set(values))

    def _update_re_count(self, *_args) -> None:
        n = sum(1 for c in self.re_checks if c.isChecked())
        if hasattr(self, "re_count_label"):
            self.re_count_label.setText(f"{n} of {len(self.re_checks)} Reynolds numbers selected")
        if hasattr(self, "calc_btn"):
            exe_ok = bool(self._xfoil_exe and Path(self._xfoil_exe).exists())
            self.calc_btn.setEnabled(exe_ok and n > 0)

    def _select_all_re(self) -> None:
        for c in self.re_checks:
            c.blockSignals(True)
            c.setChecked(True)
            c.blockSignals(False)
        self._update_re_count()

    def _unselect_all_re(self) -> None:
        for c in self.re_checks:
            c.blockSignals(True)
            c.setChecked(False)
            c.blockSignals(False)
        self._update_re_count()

    def parameters(self) -> dict:
        return {
            "polar_type": int(self.type_combo.currentData()),
            "reynolds_list": self._selected_reynolds(),
            "mach": float(self.mach_spin.value()),
            "ncrit": float(self.ncrit_spin.value()),
            "alpha_start": float(self.alpha_start_spin.value()),
            "alpha_end": float(self.alpha_end_spin.value()),
            "alpha_step": float(self.alpha_step_spin.value()),
            "iterations": int(self.iter_spin.value()),
        }

    def calculate_all(self) -> list[int]:
        """Run XFoil for every selected Reynolds number; return the saved polar ids."""
        self.saved_polar_ids = []
        self.saved_polar_id = None
        self.results = []
        self.failed_reynolds = []
        if self._xfoil_exe is None or not Path(self._xfoil_exe).exists():
            self.status_label.setStyleSheet("color: #b42318;")
            self.status_label.setText("Xfoil.exe not found.")
            return []
        p = self.parameters()
        reynolds_list = p["reynolds_list"]
        if not reynolds_list:
            self.status_label.setStyleSheet("color: #b42318;")
            self.status_label.setText("Select at least one Reynolds number.")
            return []
        self.calc_btn.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        total = len(reynolds_list)
        try:
            for idx, re_val in enumerate(reynolds_list, start=1):
                self.status_label.setStyleSheet("color: #1d4ed8;")
                self.status_label.setText(
                    f"Running XFoil… ({idx}/{total}) Re {re_val:,.0f}, type {p['polar_type']}, "
                    f"timeout {self._settings.timeout_s:g} s per Re"
                )
                QApplication.processEvents()
                try:
                    res = run_xfoil_polar(
                        self._xfoil_exe, self._geom,
                        reynolds=re_val, mach=p["mach"], ncrit=p["ncrit"],
                        alpha_start=p["alpha_start"], alpha_end=p["alpha_end"], alpha_step=p["alpha_step"],
                        polar_type=p["polar_type"], iterations=p["iterations"],
                        timeout_s=float(self._settings.timeout_s), airfoil_name=self._airfoil_name,
                        vacc=float(self._settings.vacc) if self._settings.vacc > 0 else None,
                    )
                except Exception as exc:  # noqa: BLE001 (timeout/failed convergence for one Re)
                    self.failed_reynolds.append((re_val, str(exc)))
                    QApplication.processEvents()
                    continue
                self.results.append(res)
                self.result = res
                polar = res.polar
                note = (
                    f"XFoil Type {p['polar_type']} · alpha {p['alpha_start']:g}..{p['alpha_end']:g} "
                    f"step {p['alpha_step']:g} · {res.elapsed_s:.2f} s"
                )
                try:
                    new_id = db.save_polar(
                        self._conn, self._airfoil_id, polar.name, polar.points,
                        source="xfoil", polar_type=p["polar_type"], reynolds=re_val,
                        mach=p["mach"], ncrit=p["ncrit"], note=note, is_custom=True,
                        created_utc=polar.created_utc,
                    )
                except Exception as exc:  # noqa: BLE001
                    self.failed_reynolds.append((re_val, f"save failed: {exc}"))
                    continue
                self.saved_polar_ids.append(new_id)
                self.saved_polar_id = self.saved_polar_ids[0]
        finally:
            QApplication.restoreOverrideCursor()
            self._update_re_count()

        if self.saved_polar_ids:
            msg = (
                f"Saved {len(self.saved_polar_ids)} of {total} polar(s) for “{self._airfoil_name}”: "
                + ", ".join(f"#{pid}" for pid in self.saved_polar_ids)
            )
            if self.failed_reynolds:
                msg += " · failed Re: " + ", ".join(f"{re_val:,.0f}" for re_val, _ in self.failed_reynolds)
            self.status_label.setStyleSheet("color: #1d4ed8;")
            self.status_label.setText(msg)
            if self.failed_reynolds:
                details = "\n".join(f"Re {re_val:,.0f}: {err}" for re_val, err in self.failed_reynolds)
                QMessageBox.warning(self, "Some XFoil runs failed", msg + "\n\n" + details)
        else:
            detail = "; ".join(f"Re {re_val:,.0f}: {err}" for re_val, err in self.failed_reynolds) or "No polar produced."
            self.status_label.setStyleSheet("color: #b42318;")
            self.status_label.setText(detail)
            QMessageBox.warning(self, "XFoil calculation failed", detail)
        return list(self.saved_polar_ids)

    def calculate(self) -> int | None:
        """Backward-compatible helper: compute the selected Re list, return the first new id."""
        ids = self.calculate_all()
        return ids[0] if ids else None

    def _on_calculate(self) -> None:
        if self.calculate_all():
            self.accept()


# --------------------------------------------------------------------------- #
# Delete custom / imported polars dialog
# --------------------------------------------------------------------------- #
class DeletePolarsDialog(QDialog):
    def __init__(self, parent: QWidget | None, conn) -> None:
        super().__init__(parent)
        self._conn = conn
        self.setWindowTitle("Delete polars")
        self.resize(880, 520)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("Custom / XFoil / imported polars (legacy database polars are read-only):", self))
        self.summaries = db.list_polars(conn, custom_only=True)
        self.table = QTableWidget(len(self.summaries), 6, self)
        self.table.setHorizontalHeaderLabels(["Airfoil", "Polar", "Re", "Type", "Source", "Points"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for r, s in enumerate(self.summaries):
            values = [s.airfoil_name, s.name, f"{s.reynolds:,.0f}", str(s.polar_type), s.source, str(s.point_count)]
            for c, v in enumerate(values):
                self.table.setItem(r, c, QTableWidgetItem(v))
        root.addWidget(self.table, 1)
        if not self.summaries:
            root.addWidget(_small_label("No custom/imported polars are stored in the database.", self))
        row = QHBoxLayout()
        row.addStretch(1)
        self.del_btn = QPushButton("Delete selected", self)
        self.del_btn.setEnabled(bool(self.summaries))
        self.del_btn.clicked.connect(self.accept)
        cancel = QPushButton("Cancel", self)
        cancel.clicked.connect(self.reject)
        row.addWidget(self.del_btn)
        row.addWidget(cancel)
        root.addLayout(row)

    def selected_ids(self) -> list[int]:
        rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
        return [self.summaries[r].id for r in rows if 0 <= r < len(self.summaries)]


# --------------------------------------------------------------------------- #
# Type 2 setup dialog: several airfoils at ONE Reynolds number
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Type2Request:
    airfoil_ids: list[int]
    reynolds: float
    alpha_start: float = -8.0
    alpha_end: float = 13.0
    alpha_step: float = 0.5
    recompute: bool = False


class PolarType2Dialog(QDialog):
    """Drawing polar settings (type 2): pick up to 5 airfoils and one Re."""

    MAX_AIRFOILS = 5

    def __init__(self, parent: QWidget | None, conn, current_airfoil_id: int | None = None) -> None:
        super().__init__(parent)
        self._conn = conn
        self.setWindowTitle("Drawing polar settings (type 2 = several airfoils Vs one Re)")
        self.setMinimumWidth(840)

        root = QVBoxLayout(self)
        title = QLabel("Drawing polar settings (type 2 = several airfoils Vs one Re)", self)
        f = QFont(title.font())
        f.setBold(True)
        f.setPointSize(f.pointSize() + 2)
        title.setFont(f)
        root.addWidget(title)
        root.addWidget(_small_label(
            "Select the airfoils and ONE Reynolds number; the polar graphs for that Reynolds "
            "number are then drawn together for all checked airfoils.", self
        ))

        # ---------------- Airfoil analysis ----------------
        box = QGroupBox("Airfoil analysis:", self)
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(8)
        self._airfoils = db.list_airfoils(conn)
        names = [a.name for a in self._airfoils]
        ids = [a.id for a in self._airfoils]
        cur_idx = ids.index(current_airfoil_id) if current_airfoil_id in ids else 0
        self.airfoil_checks: list[QCheckBox] = []
        self.airfoil_combos: list[QComboBox] = []
        self.color_swatches: list[QLabel] = []
        for i in range(self.MAX_AIRFOILS):
            chk = QCheckBox(f"Airfoil #{i + 1} name:", box)
            chk.setChecked(i == 0)
            combo = QComboBox(box)
            combo.addItems(names)
            combo.setMaxVisibleItems(20)
            if names:
                combo.setCurrentIndex((cur_idx + i) % len(names))
            combo.setToolTip("Choose an airfoil for this row")
            swatch = QLabel(box)
            swatch.setFixedSize(24, 16)
            swatch.setToolTip("Curve colour in the polar graphs")
            grid.addWidget(chk, i, 0)
            grid.addWidget(combo, i, 1)
            grid.addWidget(swatch, i, 2)
            chk.toggled.connect(self._update_swatches)
            combo.currentIndexChanged.connect(self._update_swatches)
            self.airfoil_checks.append(chk)
            self.airfoil_combos.append(combo)
            self.color_swatches.append(swatch)
        grid.setColumnStretch(1, 1)
        root.addWidget(box)

        # ---------------- Alpha angle analysis ----------------
        alpha_box = QGroupBox("Alpha angle analysis:", self)
        ah = QHBoxLayout(alpha_box)
        self.alpha_lower_spin = self._dspin(-30.0, 30.0, -8.0, 0.5, 2)
        self.alpha_upper_spin = self._dspin(-30.0, 30.0, 13.0, 0.5, 2)
        self.alpha_step_spin = self._dspin(0.05, 5.0, 0.5, 0.05, 2)
        for label, w in (("Lower alpha:", self.alpha_lower_spin),
                         ("Upper alpha:", self.alpha_upper_spin),
                         ("Step:", self.alpha_step_spin)):
            ah.addWidget(QLabel(label, alpha_box))
            ah.addWidget(w)
        ah.addStretch(1)
        root.addWidget(alpha_box)

        # ---------------- Single Reynolds number ----------------
        re_row = QHBoxLayout()
        re_row.addWidget(QLabel("Reynolds number:", self))
        self.re_combo = QComboBox(self)
        self.re_combo.setEditable(True)
        self.re_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.re_combo.setMinimumWidth(140)
        re_values = db.polar_reynolds_values(conn)
        if not re_values:
            re_values = [30000.0, 40000.0, 50000.0, 60000.0, 70000.0, 80000.0, 90000.0, 100000.0,
                         110000.0, 120000.0, 130000.0, 140000.0, 150000.0, 170000.0, 200000.0,
                         250000.0, 300000.0, 350000.0, 400000.0, 500000.0]
        for v in re_values:
            self.re_combo.addItem(f"{v:.0f}", float(v))
        idx = self.re_combo.findData(100000.0)
        self.re_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.re_combo.setToolTip("Select a pre-processed Reynolds number or type any custom value")
        re_row.addWidget(self.re_combo)
        re_row.addWidget(_small_label("(pre-processed values listed — or type a custom Reynolds number)", self))
        re_row.addStretch(1)
        root.addLayout(re_row)

        self.recompute_chk = QCheckBox("Re-compute polars (compute missing Re with XFoil)", self)
        self.recompute_chk.setToolTip(
            "When checked, airfoils without a polar at the chosen Re are computed with Xfoil.exe "
            "using the XFoil settings (alpha range/step and timeout apply)."
        )
        root.addWidget(self.recompute_chk)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.draw_btn = QPushButton("Draw", self)
        self.draw_btn.setDefault(True)
        self.draw_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.draw_btn)
        btn_row.addWidget(cancel_btn)
        root.addLayout(btn_row)
        self._update_swatches()

    @staticmethod
    def _dspin(minimum: float, maximum: float, value: float, step: float, decimals: int) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(minimum, maximum)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setValue(value)
        return sp

    def selected_airfoil_ids(self) -> list[int]:
        out: list[int] = []
        for i, chk in enumerate(self.airfoil_checks):
            if not chk.isChecked():
                continue
            idx = self.airfoil_combos[i].currentIndex()
            if 0 <= idx < len(self._airfoils):
                aid = int(self._airfoils[idx].id)
                if aid not in out:
                    out.append(aid)
        return out

    def _update_swatches(self, *_args) -> None:
        # Viewer colours follow the checked airfoils sorted by name (same order as the curves).
        checked: list[tuple[str, int]] = []
        for i, chk in enumerate(self.airfoil_checks):
            if not chk.isChecked():
                continue
            idx = self.airfoil_combos[i].currentIndex()
            if 0 <= idx < len(self._airfoils):
                a = self._airfoils[idx]
                checked.append((a.name.lower(), i))
        checked.sort(key=lambda t: t[0])
        colors: dict[int, str] = {}
        for rank, (_name, row) in enumerate(checked):
            colors[row] = POLAR_PALETTE[rank % len(POLAR_PALETTE)]
        for i, swatch in enumerate(self.color_swatches):
            if i in colors:
                swatch.setStyleSheet(
                    f"background-color: {colors[i]}; border: 1px solid #475569; border-radius: 2px;"
                )
            else:
                swatch.setStyleSheet("background-color: #e5e7eb; border: 1px solid #cbd5e1; border-radius: 2px;")

    def reynolds(self) -> float:
        text = self.re_combo.currentText().strip().replace(",", "").replace(" ", "")
        value = float(text)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Reynolds number must be a positive number.")
        return value

    def request(self) -> Type2Request:
        return Type2Request(
            airfoil_ids=self.selected_airfoil_ids(),
            reynolds=self.reynolds(),
            alpha_start=float(self.alpha_lower_spin.value()),
            alpha_end=float(self.alpha_upper_spin.value()),
            alpha_step=float(self.alpha_step_spin.value()),
            recompute=bool(self.recompute_chk.isChecked()),
        )

    def accept(self) -> None:  # noqa: D401
        if not self.selected_airfoil_ids():
            QMessageBox.warning(self, "Type 2 polars", "Check at least one airfoil.")
            return
        try:
            re_val = self.reynolds()
        except ValueError as exc:
            QMessageBox.warning(self, "Reynolds number", f"Invalid Reynolds number:\n{exc}")
            return
        if re_val <= 0.0:
            QMessageBox.warning(self, "Reynolds number", "Reynolds number must be positive.")
            return
        if self.alpha_lower_spin.value() > self.alpha_upper_spin.value():
            QMessageBox.warning(self, "Alpha range", "Lower alpha must not exceed Upper alpha.")
            return
        if self.alpha_step_spin.value() <= 0.0:
            QMessageBox.warning(self, "Alpha range", "Alpha step must be > 0.")
            return
        super().accept()


# --------------------------------------------------------------------------- #
# Type 3: ONE airfoil, selected Reynolds numbers × selected alpha values
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Type3Request:
    airfoil_id: int
    reynolds_list: list[float]
    alpha_list: list[float]
    log_x: bool = False
    clip_grid: bool = True
    recompute: bool = False


class PolarType3Dialog(QDialog):
    """Drawing polar settings (type 3): one airfoil, several Re values, several alphas."""

    STANDARD_RE = [
        30000.0, 40000.0, 50000.0, 60000.0, 70000.0,
        80000.0, 90000.0, 100000.0, 110000.0, 120000.0,
        130000.0, 140000.0, 150000.0, 170000.0, 200000.0,
        250000.0, 300000.0, 350000.0, 400000.0, 500000.0,
    ]
    ALPHA_VALUES = [-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0,
                    3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0]
    DEFAULT_RE = [30000.0, 60000.0, 90000.0, 120000.0, 150000.0, 250000.0, 400000.0]
    DEFAULT_ALPHA = [-2.0, 0.0, 2.0, 4.0, 10.0]

    def __init__(self, parent: QWidget | None, conn, current_airfoil_id: int | None = None) -> None:
        super().__init__(parent)
        self._conn = conn
        self.setWindowTitle("Drawing polar settings (type 3 = one airfoil Vs several values of alpha)")
        self.setMinimumWidth(920)

        root = QVBoxLayout(self)
        title = QLabel("Drawing polar settings (type 3 = one airfoil Vs several values of alpha)", self)
        f = QFont(title.font())
        f.setBold(True)
        f.setPointSize(f.pointSize() + 2)
        title.setFont(f)
        root.addWidget(title)
        root.addWidget(_small_label(
            "Select ONE airfoil, the Reynolds numbers and the alpha values. "
            "Cl, Cd, Cm and Cl/Cd are then plotted against Reynolds number for each selected alpha.", self
        ))

        # ---------------- Airfoil (single) ----------------
        arow = QHBoxLayout()
        arow.addWidget(QLabel("Airfoil name:", self))
        self._airfoils = db.list_airfoils(conn)
        self.airfoil_combo = QComboBox(self)
        self.airfoil_combo.addItems([a.name for a in self._airfoils])
        self.airfoil_combo.setMaxVisibleItems(20)
        ids = [a.id for a in self._airfoils]
        if current_airfoil_id in ids:
            self.airfoil_combo.setCurrentIndex(ids.index(current_airfoil_id))
        self.airfoil_combo.setMinimumWidth(280)
        arow.addWidget(self.airfoil_combo)
        arow.addStretch(1)
        root.addLayout(arow)

        # ---------------- Re + Alpha groups side by side ----------------
        cols = QHBoxLayout()
        re_box = QGroupBox("Reynolds number analysis:", self)
        re_grid = QGridLayout(re_box)
        self._re_values = sorted(set(self.STANDARD_RE) | set(db.polar_reynolds_values(conn)))
        self.re_checks: list[QCheckBox] = []
        self.re_spins: list[QDoubleSpinBox] = []
        rows_re = (len(self._re_values) + 1) // 2  # two columns
        for idx, value in enumerate(self._re_values):
            r = idx % rows_re if len(self._re_values) <= 20 else idx // 2
            c = idx // rows_re if len(self._re_values) <= 20 else idx % 2
            chk = QCheckBox(f"{value:.0f}", re_box)
            chk.setChecked(value in self.DEFAULT_RE)
            chk.setToolTip("Check to include this Reynolds number")
            re_grid.addWidget(chk, r, c)
            self.re_checks.append(chk)
        re_btns = QHBoxLayout()
        self.btn_re_all = QPushButton("Select all", re_box)
        self.btn_re_none = QPushButton("Unselect all", re_box)
        self.btn_re_all.clicked.connect(lambda: self._set_all(self.re_checks, True))
        self.btn_re_none.clicked.connect(lambda: self._set_all(self.re_checks, False))
        re_btns.addWidget(self.btn_re_all)
        re_btns.addWidget(self.btn_re_none)
        re_grid.addLayout(re_btns, rows_re, 0, 1, 2)
        cols.addWidget(re_box, 1)

        alpha_box = QGroupBox("Alpha angle analysis:", self)
        alpha_grid = QGridLayout(alpha_box)
        self.alpha_checks: list[QCheckBox] = []
        self.alpha_swatches: list[QLabel] = []
        for idx, value in enumerate(self.ALPHA_VALUES):
            cell = QWidget(alpha_box)
            h = QHBoxLayout(cell)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(3)
            chk = QCheckBox(f"{value:.2f}", cell)
            chk.setChecked(value in self.DEFAULT_ALPHA)
            chk.toggled.connect(self._update_alpha_swatches)
            sw = QLabel(cell)
            sw.setFixedSize(20, 14)
            h.addWidget(chk)
            h.addWidget(sw)
            r, c = idx % 11, idx // 11
            alpha_grid.addWidget(cell, r, c)
            self.alpha_checks.append(chk)
            self.alpha_swatches.append(sw)
        alpha_btns = QHBoxLayout()
        self.btn_alpha_all = QPushButton("Select all", alpha_box)
        self.btn_alpha_none = QPushButton("Unselect all", alpha_box)
        self.btn_alpha_all.clicked.connect(lambda: self._set_all(self.alpha_checks, True))
        self.btn_alpha_none.clicked.connect(lambda: self._set_all(self.alpha_checks, False))
        alpha_btns.addWidget(self.btn_alpha_all)
        alpha_btns.addWidget(self.btn_alpha_none)
        alpha_grid.addLayout(alpha_btns, 11, 0, 1, 2)
        cols.addWidget(alpha_box, 1)
        root.addLayout(cols)

        opts = QHBoxLayout()
        self.log_x_chk = QCheckBox("Logarithmic X axis", self)
        self.clip_grid_chk = QCheckBox("Clip the drawings into the grid", self)
        self.clip_grid_chk.setChecked(True)
        self.recompute_chk = QCheckBox("Re-compute polars (compute missing Re with XFoil)", self)
        opts.addWidget(self.log_x_chk)
        opts.addWidget(self.clip_grid_chk)
        opts.addWidget(self.recompute_chk)
        opts.addStretch(1)
        root.addLayout(opts)

        btn_row = QHBoxLayout()
        self.reset_btn = QPushButton("Reset to default pre-processed values", self)
        self.reset_btn.clicked.connect(self._reset_defaults)
        btn_row.addWidget(self.reset_btn)
        btn_row.addStretch(1)
        self.draw_btn = QPushButton("Draw", self)
        self.draw_btn.setDefault(True)
        self.draw_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.draw_btn)
        btn_row.addWidget(cancel_btn)
        root.addLayout(btn_row)
        self._update_alpha_swatches()

    def _set_all(self, checks: list[QCheckBox], state: bool) -> None:
        for c in checks:
            c.blockSignals(True)
            c.setChecked(state)
            c.blockSignals(False)
        self._update_alpha_swatches()

    def _update_alpha_swatches(self, *_args) -> None:
        selected = [i for i, c in enumerate(self.alpha_checks) if c.isChecked()]
        colors = {i: POLAR_PALETTE[rank % len(POLAR_PALETTE)] for rank, i in enumerate(selected)}
        for i, sw in enumerate(self.alpha_swatches):
            if i in colors:
                sw.setStyleSheet(f"background-color: {colors[i]}; border: 1px solid #475569; border-radius: 2px;")
            else:
                sw.setStyleSheet("background-color: #e5e7eb; border: 1px solid #cbd5e1; border-radius: 2px;")

    def _reset_defaults(self) -> None:
        for chk, value in zip(self.re_checks, self._re_values):
            chk.blockSignals(True)
            chk.setChecked(value in self.DEFAULT_RE)
            chk.blockSignals(False)
        for chk, value in zip(self.alpha_checks, self.ALPHA_VALUES):
            chk.blockSignals(True)
            chk.setChecked(value in self.DEFAULT_ALPHA)
            chk.blockSignals(False)
        self.log_x_chk.setChecked(False)
        self.clip_grid_chk.setChecked(True)
        self.recompute_chk.setChecked(False)
        self._update_alpha_swatches()

    def selected_airfoil_id(self) -> int | None:
        idx = self.airfoil_combo.currentIndex()
        if 0 <= idx < len(self._airfoils):
            return int(self._airfoils[idx].id)
        return None

    def selected_reynolds(self) -> list[float]:
        return sorted({float(v) for v, c in zip(self._re_values, self.re_checks) if c.isChecked()})

    def selected_alphas(self) -> list[float]:
        return sorted({float(v) for v, c in zip(self.ALPHA_VALUES, self.alpha_checks) if c.isChecked()})

    def request(self) -> Type3Request:
        aid = self.selected_airfoil_id()
        if aid is None:
            raise ValueError("Select an airfoil.")
        return Type3Request(
            airfoil_id=aid,
            reynolds_list=self.selected_reynolds(),
            alpha_list=self.selected_alphas(),
            log_x=bool(self.log_x_chk.isChecked()),
            clip_grid=bool(self.clip_grid_chk.isChecked()),
            recompute=bool(self.recompute_chk.isChecked()),
        )

    def accept(self) -> None:  # noqa: D401
        if self.selected_airfoil_id() is None:
            QMessageBox.warning(self, "Type 3 polars", "Select an airfoil.")
            return
        if not self.selected_reynolds():
            QMessageBox.warning(self, "Type 3 polars", "Select at least one Reynolds number.")
            return
        if not self.selected_alphas():
            QMessageBox.warning(self, "Type 3 polars", "Select at least one alpha value.")
            return
        super().accept()


class PolarType3ViewerDialog(QDialog):
    """Type 3 result viewer: Cl(Re), Cd(Re), Cm(Re), Cl/Cd(Re) for each selected alpha."""

    TABLE_HEADERS = ["Airfoil", "Re", "Alpha °", "Cl", "Cd", "Cm", "Cl/Cd", "Polar / source"]

    def __init__(
        self,
        parent: QWidget | None,
        conn,
        airfoil_id: int,
        polar_ids_by_re: dict[float, int],
        alpha_values: list[float],
        *,
        log_x: bool = False,
        clip_grid: bool = True,
    ) -> None:
        super().__init__(parent)
        self._conn = conn
        self._airfoil_id = int(airfoil_id)
        self._alpha_values = sorted({float(a) for a in alpha_values})
        self._log_x = bool(log_x)
        self._clip_grid = bool(clip_grid)
        summary = db.get_airfoil(conn, self._airfoil_id)
        self._airfoil_name = summary.name if summary else f"Airfoil {self._airfoil_id}"
        self._summary = summary
        self._polars: dict[float, Polar] = {}
        for re_val, pid in sorted(polar_ids_by_re.items(), key=lambda kv: kv[0]):
            p = db.load_polar(conn, int(pid))
            if p is not None and p.points:
                self._polars[float(re_val)] = p
        self._active_index = 0 if self._alpha_values else -1
        self._detached_windows: dict[str, DetachedPolarChart] = {}
        self._chart_data: dict[str, tuple[str, str, str, list[_ChartCurve]]] = {}
        self._updating_table = False
        self._updating_legend = False

        self.setWindowTitle(f"Polars of {self._airfoil_name} (type 3)")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.resize(1320, 880)

        root = QVBoxLayout(self)
        header = QLabel(f"Polars of {self._airfoil_name} (type 3)", self)
        f = QFont(header.font())
        f.setBold(True)
        f.setPointSize(f.pointSize() + 4)
        header.setFont(f)
        root.addWidget(header)
        if summary is not None:
            root.addWidget(_small_label(
                f"Max thickness {summary.max_thickness_pct:.2f}% at {summary.max_thickness_x_pct:.1f}% of the chord  ·  "
                f"Max camber {summary.max_camber_pct:.2f}% at {summary.max_camber_x_pct:.1f}% of the chord", self
            ))
        hint = QLabel("Tip: double-click any chart to pop it out in its own window. Click an alpha value in the legend or a table row to highlight its curve.", self)
        hint.setStyleSheet("color: #667085;")
        root.addWidget(hint)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, 1)

        left = QWidget(splitter)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        lv.addWidget(QLabel("Alpha values (click to highlight):", left))
        self.legend_list = QListWidget(left)
        self.legend_list.setMaximumWidth(260)
        self.legend_list.currentRowChanged.connect(self._on_legend_row)
        lv.addWidget(self.legend_list, 1)

        right = QSplitter(Qt.Orientation.Vertical, splitter)
        charts = QWidget(right)
        cg = QGridLayout(charts)
        cg.setContentsMargins(0, 0, 0, 0)
        cg.setSpacing(6)
        self.cl_plot = self._make_plot("cl", "Cl (Re)", "Re", "Cl")
        self.cd_plot = self._make_plot("cd", "Cd (Re)", "Re", "Cd")
        self.cm_plot = self._make_plot("cm", "Cm (Re)", "Re", "Cm")
        self.ld_plot = self._make_plot("ld", "Cl/Cd (Re)", "Re", "Cl/Cd")
        cg.addWidget(self.cl_plot, 0, 0)
        cg.addWidget(self.cd_plot, 0, 1)
        cg.addWidget(self.cm_plot, 1, 0)
        cg.addWidget(self.ld_plot, 1, 1)

        bottom = QWidget(right)
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 4, 0, 0)
        self.table = QTableWidget(0, len(self.TABLE_HEADERS), bottom)
        self.table.setHorizontalHeaderLabels(self.TABLE_HEADERS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        for i, w in enumerate([150, 90, 75, 80, 95, 85, 80]):
            self.table.setColumnWidth(i, w)
        self.table.setToolTip("Click any row to highlight that alpha curve (thick line)")
        self.table.cellClicked.connect(self._on_table_clicked)
        bv.addWidget(self.table, 1)

        right.addWidget(charts)
        right.addWidget(bottom)
        right.setSizes([560, 260])
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([240, 1060])
        splitter.setStretchFactor(1, 1)

        footer = QHBoxLayout()
        self.status_label = QLabel("", self)
        self.status_label.setStyleSheet("color: #1d4ed8;")
        self.status_label.setWordWrap(True)
        footer.addWidget(self.status_label, 1)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)
        self._refresh_all()

    def _make_plot(self, kind: str, title: str, xlabel: str, ylabel: str) -> _ChartPlotWidget:
        pw = _ChartPlotWidget(on_double_click=lambda k=kind: self._detach_chart(k), background="w")
        pw.setTitle(title, color="#1f2933", size="10pt")
        pw.setLabel("bottom", xlabel)
        pw.setLabel("left", ylabel)
        pw.showGrid(x=True, y=True, alpha=0.22)
        pw.hideButtons()
        pw.getAxis("bottom").enableAutoSIPrefix(False)
        pw.getAxis("left").enableAutoSIPrefix(False)
        return pw

    # -------------------------------------------------------------- data --
    def _series(self) -> dict[float, dict[str, list[tuple[float, float]]]]:
        out: dict[float, dict[str, list[tuple[float, float]]]] = {
            a: {"cl": [], "cd": [], "cm": [], "ld": []} for a in self._alpha_values
        }
        for re_val in sorted(self._polars):
            polar = self._polars[re_val]
            for a in self._alpha_values:
                pt = interpolate_point(polar, a)
                if pt is None or pt.cl is None or pt.cd is None:
                    continue
                out[a]["cl"].append((re_val, pt.cl))
                out[a]["cd"].append((re_val, pt.cd))
                if pt.cm is not None:
                    out[a]["cm"].append((re_val, pt.cm))
                if pt.cd > 1e-12:
                    out[a]["ld"].append((re_val, pt.cl / pt.cd))
        return out

    def _refresh_all(self) -> None:
        series = self._series()
        if self._alpha_values and not (0 <= self._active_index < len(self._alpha_values)):
            self._active_index = 0
        active_idx = self._active_index
        active_alpha = self._alpha_values[active_idx] if 0 <= active_idx < len(self._alpha_values) else None
        plots = {"cl": self.cl_plot, "cd": self.cd_plot, "cm": self.cm_plot, "ld": self.ld_plot}
        for pw in plots.values():
            pw.clear()
            pw.setLogMode(x=self._log_x, y=False)
        curves: dict[str, list[_ChartCurve]] = {k: [] for k in plots}
        self._updating_legend = True
        self.legend_list.clear()
        active_legend_row = -1
        for idx, a in enumerate(self._alpha_values):
            color = POLAR_PALETTE[idx % len(POLAR_PALETTE)]
            is_active = idx == active_idx
            width = 4.2 if is_active else 2.0
            label = f"Alfa {a:.1f}°"
            for kind, pw in plots.items():
                data = series[a][kind]
                if not data:
                    continue
                xs = [d[0] for d in data]
                ys = [d[1] for d in data]
                item = pw.plot(xs, ys, pen=pg.mkPen(color, width=width),
                               symbol="o", symbolSize=5, symbolBrush=color, symbolPen=color)
                item.setZValue(20 if is_active else 5)
                try:
                    item.sigClicked.connect(lambda *args, i=idx: self._select_alpha(i))
                except Exception:  # noqa: BLE001
                    pass
                curves[kind].append(_ChartCurve(idx, label, color, xs, ys))
            entry = QListWidgetItem(("➤ " if is_active else "● ") + label)
            entry.setForeground(QBrush(QColor(color)))
            if is_active:
                ef = QFont(entry.font())
                ef.setBold(True)
                entry.setFont(ef)
                active_legend_row = idx
            self.legend_list.addItem(entry)
        if active_legend_row >= 0:
            self.legend_list.setCurrentRow(active_legend_row)
        self._updating_legend = False
        for pw in plots.values():
            if pw.plotItem.listDataItems():
                pw.autoRange()
        self._chart_data = {
            "cl": ("Cl (Re)", "Re", "Cl", curves["cl"]),
            "cd": ("Cd (Re)", "Re", "Cd", curves["cd"]),
            "cm": ("Cm (Re)", "Re", "Cm", curves["cm"]),
            "ld": ("Cl/Cd (Re)", "Re", "Cl/Cd", curves["ld"]),
        }
        self._sync_detached_windows()
        self._fill_table(series, active_alpha)
        self.status_label.setText(
            f"{self._airfoil_name} · {len(self._polars)} Reynolds number(s) · {len(self._alpha_values)} alpha value(s) · "
            f"log X {'on' if self._log_x else 'off'}"
            + (f" · highlighted: Alfa {active_alpha:g}°" if active_alpha is not None else "")
        )

    def _fill_table(self, series, active_alpha: float | None) -> None:
        bold = QFont(self.table.font())
        bold.setBold(True)
        normal = QFont(self.table.font())
        self._updating_table = True
        try:
            self.table.setUpdatesEnabled(False)
            self.table.setRowCount(0)
            rows = []
            for idx, a in enumerate(self._alpha_values):
                for re_val in sorted(self._polars):
                    polar = self._polars[re_val]
                    pt = interpolate_point(polar, a)
                    if pt is None or pt.cl is None or pt.cd is None:
                        continue
                    rows.append((idx, a, re_val, polar, pt))
            self.table.setRowCount(len(rows))
            for r, (idx, a, re_val, polar, pt) in enumerate(rows):
                is_active = active_alpha is not None and abs(a - active_alpha) < 1e-9
                ld = pt.cl / pt.cd if pt.cd > 1e-12 else None
                values = [
                    ("➤ " if is_active else "") + self._airfoil_name,
                    f"{re_val:,.0f}", _fmt(a, 1), _fmt(pt.cl, 4), _fmt(pt.cd, 5),
                    _fmt(pt.cm, 4), _fmt(ld, 2), f"{polar.source}" if polar.source else "",
                ]
                for c, v in enumerate(values):
                    item = QTableWidgetItem(v)
                    if 2 <= c <= 6:
                        item.setTextAlignment(int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
                    item.setData(Qt.ItemDataRole.UserRole, idx)
                    if is_active:
                        item.setFont(bold)
                    self.table.setItem(r, c, item)
        finally:
            self.table.setUpdatesEnabled(True)
            self._updating_table = False

    # --------------------------------------------------------- selection --
    def _select_alpha(self, index: int) -> None:
        if not (0 <= index < len(self._alpha_values)):
            return
        self._active_index = int(index)
        self._refresh_all()

    def _on_legend_row(self, row: int) -> None:
        if self._updating_legend or row < 0:
            return
        self._select_alpha(row)

    def _on_table_clicked(self, row: int, _column: int = 0) -> None:
        if self._updating_table:
            return
        item = self.table.item(int(row), 0)
        if item is None:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is not None and int(idx) != self._active_index:
            self._select_alpha(int(idx))

    # ------------------------------------------------- chart pop-out etc --
    def _detach_chart(self, kind: str) -> None:
        data = self._chart_data.get(kind)
        if data is None:
            return
        title, xlabel, ylabel, curves = data
        win = self._detached_windows.get(kind)
        if win is None:
            win = DetachedPolarChart(
                None, title, xlabel, ylabel, curves, self._active_index,
                on_polar_clicked=self._select_alpha, x_log=self._log_x,
            )
            self._detached_windows[kind] = win
            win.finished.connect(lambda _result=0, k=kind: self._detached_windows.pop(k, None))
            win.showMaximized()
            win.raise_()
            win.activateWindow()
        else:
            win.set_curves(curves, self._active_index)
            win.showMaximized()
            win.raise_()
            win.activateWindow()

    def _sync_detached_windows(self) -> None:
        for kind, win in list(self._detached_windows.items()):
            data = self._chart_data.get(kind)
            if data is None or not win.isVisible():
                continue
            win.set_curves(data[3], self._active_index)

    def closeEvent(self, event) -> None:  # noqa: N802
        for win in list(self._detached_windows.values()):
            try:
                win.close()
            except Exception:  # noqa: BLE001
                pass
        self._detached_windows.clear()
        super().closeEvent(event)


# --------------------------------------------------------------------------- #
# Type 4: free criteria / advanced (up to 8 polars, per-polar edits + turbulator)
# --------------------------------------------------------------------------- #
TYPE4_COLORS = [
    "#111827", "#d92d20", "#0f766e", "#38bdf8",
    "#1d4ed8", "#1e3a8a", "#312e81", "#1e40af",
]


@dataclass(frozen=True)
class Type4PolarPlan:
    """One of the 8 Type 4 polar rows (airfoil, Re, turbulator, modifications)."""

    airfoil_id: int
    reynolds: float = 100000.0
    turb_upper: bool = False
    turb_upper_pct: float = 20.0
    turb_lower: bool = False
    turb_lower_pct: float = 20.0
    mod_thickness_pct: float | None = None
    mod_thickness_pos_pct: float | None = None
    mod_camber_pct: float | None = None
    mod_camber_pos_pct: float | None = None
    mod_le_radius_pct: float | None = None
    mod_le_blend_pct: float = 10.0
    mod_te_thickness_pct: float | None = None
    mod_te_blend_pct: float = 40.0
    mod_flap_deg: float | None = None
    mod_flap_hinge_pct: float = 20.0

    @property
    def has_modifications(self) -> bool:
        return (
            self.turb_upper
            or self.turb_lower
            or any(
                v is not None
                for v in (
                    self.mod_thickness_pct,
                    self.mod_thickness_pos_pct,
                    self.mod_camber_pct,
                    self.mod_camber_pos_pct,
                    self.mod_le_radius_pct,
                    self.mod_te_thickness_pct,
                    self.mod_flap_deg,
                )
            )
        )

    def xtr_top(self) -> float | None:
        return self.turb_upper_pct / 100.0 if self.turb_upper else None

    def xtr_bottom(self) -> float | None:
        return self.turb_lower_pct / 100.0 if self.turb_lower else None


@dataclass(frozen=True)
class Type4Request:
    plans: list[Type4PolarPlan]
    alpha_start: float = -8.0
    alpha_end: float = 13.0
    alpha_step: float = 0.5
    clip_grid: bool = True
    re_elaborate: bool = False
    rows: list[int] = field(default_factory=list)  # original Polar N. numbers (1-based)


@dataclass
class Type4PlotEntry:
    """One computed/selected Type 4 polar ready for drawing."""

    label: str          # e.g. "Polar N.1"
    color: str
    polar: Polar
    description: str    # airfoil name + modification summary
    airfoil_id: int
    reynolds: float


def type4_plan_suffix(plan: Type4PolarPlan) -> str:
    """Human-readable list of the turbulator / geometry modifications of a plan."""
    parts: list[str] = []
    if plan.turb_upper:
        parts.append(f"upper turb. at {plan.turb_upper_pct:.2f}%")
    if plan.turb_lower:
        parts.append(f"lower turb. at {plan.turb_lower_pct:.2f}%")
    if plan.mod_thickness_pct is not None:
        parts.append(f"max thick. {plan.mod_thickness_pct:.2f}%")
    if plan.mod_thickness_pos_pct is not None:
        parts.append(f"max thick. point {plan.mod_thickness_pos_pct:.2f}%")
    if plan.mod_camber_pct is not None:
        parts.append(f"max camber {plan.mod_camber_pct:.2f}%")
    if plan.mod_camber_pos_pct is not None:
        parts.append(f"max camber point {plan.mod_camber_pos_pct:.2f}%")
    if plan.mod_le_radius_pct is not None:
        parts.append(
            f"leading edge radius {plan.mod_le_radius_pct:.2f}% "
            f"(blend {plan.mod_le_blend_pct:.2f}%)"
        )
    if plan.mod_te_thickness_pct is not None:
        parts.append(
            f"trailing edge {plan.mod_te_thickness_pct:.2f}% "
            f"(blend {plan.mod_te_blend_pct:.2f}%)"
        )
    if plan.mod_flap_deg is not None:
        parts.append(
            f"flap {plan.mod_flap_deg:.2f}° (hinge {plan.mod_flap_hinge_pct:.2f}%)"
        )
    return "".join(" - " + p for p in parts)


class _AirfoilPickerDialog(QDialog):
    """Small searchable airfoil chooser used by the Type 4 data-setting dialog."""

    def __init__(self, parent: QWidget | None, conn, current_id: int | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select airfoil")
        self.resize(420, 520)
        self._airfoils = db.list_airfoils(conn)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("Filter by name:", self))
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Type part of the airfoil name…")
        self.search.setClearButtonEnabled(True)
        root.addWidget(self.search)
        self.list = QListWidget(self)
        current_row = 0
        for i, a in enumerate(self._airfoils):
            item = QListWidgetItem(a.name)
            item.setData(Qt.ItemDataRole.UserRole, int(a.id))
            self.list.addItem(item)
            if current_id is not None and int(a.id) == int(current_id):
                current_row = i
        if self._airfoils:
            self.list.setCurrentRow(current_row)
        root.addWidget(self.list, 1)
        btns = QHBoxLayout()
        btns.addStretch(1)
        ok = QPushButton("OK", self)
        ok.setDefault(True)
        ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel", self)
        cancel.clicked.connect(self.reject)
        btns.addWidget(ok)
        btns.addWidget(cancel)
        root.addLayout(btns)
        self.search.textChanged.connect(self._filter)
        self.list.itemDoubleClicked.connect(lambda *_: self.accept())

    def _filter(self, text: str) -> None:
        q = text.strip().lower()
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setHidden(bool(q) and q not in item.text().lower())
        for i in range(self.list.count()):
            if not self.list.item(i).isHidden():
                self.list.setCurrentRow(i)
                break

    def selected_airfoil_id(self) -> int | None:
        item = self.list.currentItem()
        if item is None or item.isHidden():
            return None
        data = item.data(Qt.ItemDataRole.UserRole)
        return int(data) if data is not None else None


def _type4_spin(minimum: float, maximum: float, value: float, step: float, decimals: int = 2) -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setRange(minimum, maximum)
    sp.setDecimals(decimals)
    sp.setSingleStep(step)
    sp.setValue(value)
    sp.setMinimumWidth(78)
    return sp


class PolarType4DataSettingDialog(QDialog):
    """Per-polar setting editor (airfoil, Re, turbulator and geometry modifications)."""

    def __init__(self, parent: QWidget | None, conn, plan: Type4PolarPlan) -> None:
        super().__init__(parent)
        self._conn = conn
        self._plan = plan
        self._airfoil_id = int(plan.airfoil_id)
        self.setWindowTitle("Polar data setting...")
        self.setMinimumWidth(780)

        root = QVBoxLayout(self)
        air_row = QHBoxLayout()
        air_row.addWidget(QLabel("Airfoil to analyze:", self))
        self.airfoil_edit = QLineEdit(self)
        self.airfoil_edit.setReadOnly(True)
        air_row.addWidget(self.airfoil_edit, 1)
        self.btn_select_airfoil = QPushButton("<- Select airfoil", self)
        self.btn_select_airfoil.clicked.connect(self._select_airfoil)
        air_row.addWidget(self.btn_select_airfoil)
        root.addLayout(air_row)
        self.info_label = _small_label("", self)
        self.info_label.setContentsMargins(18, 0, 0, 6)
        root.addWidget(self.info_label)

        re_row = QHBoxLayout()
        re_row.addWidget(QLabel("Reynolds number:", self))
        self.re_combo = QComboBox(self)
        self.re_combo.setEditable(True)
        self.re_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.re_combo.setMinimumWidth(150)
        re_values = sorted(
            set([30000.0, 40000.0, 50000.0, 60000.0, 70000.0, 80000.0, 90000.0,
                 100000.0, 110000.0, 120000.0, 130000.0, 140000.0, 150000.0, 170000.0,
                 200000.0, 250000.0, 300000.0, 350000.0, 400000.0, 500000.0])
            | {float(v) for v in db.polar_reynolds_values(conn)}
        )
        for v in re_values:
            self.re_combo.addItem(f"{v:.0f}", float(v))
        if plan.reynolds > 0:
            self.re_combo.setCurrentText(f"{plan.reynolds:.0f}")
        else:
            self.re_combo.setCurrentText("100000")
        re_row.addWidget(self.re_combo)
        re_row.addStretch(1)
        root.addLayout(re_row)
        root.addSpacing(4)

        # ---------------- Turbulator ----------------
        self.turb_upper_chk = QCheckBox("Turbulator placed at", self)
        self.turb_upper_chk.setChecked(bool(plan.turb_upper))
        self.turb_upper_spin = _type4_spin(0.1, 100.0, float(plan.turb_upper_pct), 0.5, 2)
        turb_u_row = QHBoxLayout()
        turb_u_row.addWidget(self.turb_upper_chk)
        turb_u_row.addWidget(self.turb_upper_spin)
        turb_u_row.addWidget(QLabel("% of airfoil upper part", self))
        turb_u_row.addStretch(1)
        root.addLayout(turb_u_row)

        self.turb_lower_chk = QCheckBox("Turbulator placed at", self)
        self.turb_lower_chk.setChecked(bool(plan.turb_lower))
        self.turb_lower_spin = _type4_spin(0.1, 100.0, float(plan.turb_lower_pct), 0.5, 2)
        turb_l_row = QHBoxLayout()
        turb_l_row.addWidget(self.turb_lower_chk)
        turb_l_row.addWidget(self.turb_lower_spin)
        turb_l_row.addWidget(QLabel("% of airfoil lower part", self))
        turb_l_row.addStretch(1)
        root.addLayout(turb_l_row)
        root.addSpacing(4)

        # ---------------- Geometry modifications ----------------
        self.thick_chk = QCheckBox("Set airfoil maximum thickness =", self)
        self.thick_chk.setChecked(plan.mod_thickness_pct is not None)
        self.thick_spin = _type4_spin(0.1, 60.0,
                                      float(plan.mod_thickness_pct if plan.mod_thickness_pct is not None else 10.0), 0.5, 2)
        self._add_spin_row(self.thick_chk, self.thick_spin, "%", root)

        self.thick_pos_chk = QCheckBox("Set airfoil maximum thickness point at", self)
        self.thick_pos_chk.setChecked(plan.mod_thickness_pos_pct is not None)
        self.thick_pos_spin = _type4_spin(1.0, 99.0,
                                          float(plan.mod_thickness_pos_pct if plan.mod_thickness_pos_pct is not None else 30.0), 0.5, 2)
        self._add_spin_row(self.thick_pos_chk, self.thick_pos_spin, "% of the chord", root)

        self.camber_chk = QCheckBox("Set airfoil maximum camber =", self)
        self.camber_chk.setChecked(plan.mod_camber_pct is not None)
        self.camber_spin = _type4_spin(0.0, 20.0,
                                       float(plan.mod_camber_pct if plan.mod_camber_pct is not None else 2.0), 0.25, 2)
        self._add_spin_row(self.camber_chk, self.camber_spin, "%", root)

        self.camber_pos_chk = QCheckBox("Set airfoil maximum camber point at", self)
        self.camber_pos_chk.setChecked(plan.mod_camber_pos_pct is not None)
        self.camber_pos_spin = _type4_spin(1.0, 99.0,
                                           float(plan.mod_camber_pos_pct if plan.mod_camber_pos_pct is not None else 30.0), 0.5, 2)
        self._add_spin_row(self.camber_pos_chk, self.camber_pos_spin, "% of the chord", root)
        root.addSpacing(4)

        self.le_chk = QCheckBox("Set leading edge radius =", self)
        self.le_chk.setChecked(plan.mod_le_radius_pct is not None)
        self.le_spin = _type4_spin(1.0, 1000.0,
                                   float(plan.mod_le_radius_pct if plan.mod_le_radius_pct is not None else 100.0), 5.0, 2)
        self.le_blend_spin = _type4_spin(1.0, 50.0, float(plan.mod_le_blend_pct), 1.0, 2)
        row = QHBoxLayout()
        row.addWidget(self.le_chk)
        row.addWidget(self.le_spin)
        row.addWidget(QLabel("% of original value, blending it at", self))
        row.addWidget(self.le_blend_spin)
        row.addWidget(QLabel("% of the chord", self))
        row.addStretch(1)
        root.addLayout(row)

        self.te_chk = QCheckBox("Set trailing edge thickness =", self)
        self.te_chk.setChecked(plan.mod_te_thickness_pct is not None)
        self.te_spin = _type4_spin(0.0, 10.0,
                                   float(plan.mod_te_thickness_pct if plan.mod_te_thickness_pct is not None else 0.0), 0.1, 2)
        self.te_blend_spin = _type4_spin(1.0, 90.0, float(plan.mod_te_blend_pct), 1.0, 2)
        row = QHBoxLayout()
        row.addWidget(self.te_chk)
        row.addWidget(self.te_spin)
        row.addWidget(QLabel("%, blending it at", self))
        row.addWidget(self.te_blend_spin)
        row.addWidget(QLabel("% of the chord (from the T.E.)", self))
        row.addStretch(1)
        root.addLayout(row)

        self.flap_chk = QCheckBox("Apply a flap deflection of", self)
        self.flap_chk.setChecked(plan.mod_flap_deg is not None)
        self.flap_spin = _type4_spin(-45.0, 45.0,
                                     float(plan.mod_flap_deg if plan.mod_flap_deg is not None else 0.0), 0.5, 2)
        self.flap_hinge_spin = _type4_spin(1.0, 99.0, float(plan.mod_flap_hinge_pct), 1.0, 2)
        row = QHBoxLayout()
        row.addWidget(self.flap_chk)
        row.addWidget(self.flap_spin)
        row.addWidget(QLabel("degree (positive = down), hinged at", self))
        row.addWidget(self.flap_hinge_spin)
        row.addWidget(QLabel("% of the chord (from the T.E.)", self))
        row.addStretch(1)
        root.addLayout(row)

        # Enable/disable each numeric field with its checkbox.
        for chk, spins in (
            (self.turb_upper_chk, [self.turb_upper_spin]),
            (self.turb_lower_chk, [self.turb_lower_spin]),
            (self.thick_chk, [self.thick_spin]),
            (self.thick_pos_chk, [self.thick_pos_spin]),
            (self.camber_chk, [self.camber_spin]),
            (self.camber_pos_chk, [self.camber_pos_spin]),
            (self.le_chk, [self.le_spin, self.le_blend_spin]),
            (self.te_chk, [self.te_spin, self.te_blend_spin]),
            (self.flap_chk, [self.flap_spin, self.flap_hinge_spin]),
        ):
            for sp in spins:
                sp.setEnabled(chk.isChecked())
            chk.toggled.connect(lambda state, ss=spins: [s.setEnabled(state) for s in ss])

        root.addSpacing(8)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        ok = QPushButton("OK", self)
        ok.setDefault(True)
        ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel", self)
        cancel.clicked.connect(self.reject)
        btn_row.addWidget(ok)
        btn_row.addWidget(cancel)
        btn_row.addStretch(1)
        root.addLayout(btn_row)
        self._set_airfoil(self._airfoil_id)

    def _add_spin_row(self, chk: QCheckBox, spin: QDoubleSpinBox, tail: str, root: QVBoxLayout) -> None:
        row = QHBoxLayout()
        row.addWidget(chk)
        row.addWidget(spin)
        row.addWidget(QLabel(tail, self))
        row.addStretch(1)
        root.addLayout(row)

    def _set_airfoil(self, airfoil_id: int) -> None:
        summary = db.get_airfoil(self._conn, int(airfoil_id))
        if summary is None:
            return
        self._airfoil_id = int(summary.id)
        self.airfoil_edit.setText(summary.name)
        self.info_label.setText(
            f"Max thickness {summary.max_thickness_pct:.2f}% at {summary.max_thickness_x_pct:.1f}% of the chord - "
            f"Max camber {summary.max_camber_pct:.2f}% at {summary.max_camber_x_pct:.1f}% of the chord"
        )

    def _select_airfoil(self) -> None:
        picker = _AirfoilPickerDialog(self, self._conn, self._airfoil_id)
        if picker.exec() == QDialog.DialogCode.Accepted:
            aid = picker.selected_airfoil_id()
            if aid is not None:
                self._set_airfoil(aid)

    def reynolds(self) -> float:
        text = self.re_combo.currentText().strip().replace(",", "").replace(" ", "")
        value = float(text)
        if not math.isfinite(value) or value < 100.0:
            raise ValueError("Reynolds number must be a number >= 100.")
        return value

    def plan(self) -> Type4PolarPlan:
        return Type4PolarPlan(
            airfoil_id=int(self._airfoil_id),
            reynolds=self.reynolds(),
            turb_upper=bool(self.turb_upper_chk.isChecked()),
            turb_upper_pct=float(self.turb_upper_spin.value()),
            turb_lower=bool(self.turb_lower_chk.isChecked()),
            turb_lower_pct=float(self.turb_lower_spin.value()),
            mod_thickness_pct=float(self.thick_spin.value()) if self.thick_chk.isChecked() else None,
            mod_thickness_pos_pct=float(self.thick_pos_spin.value()) if self.thick_pos_chk.isChecked() else None,
            mod_camber_pct=float(self.camber_spin.value()) if self.camber_chk.isChecked() else None,
            mod_camber_pos_pct=float(self.camber_pos_spin.value()) if self.camber_pos_chk.isChecked() else None,
            mod_le_radius_pct=float(self.le_spin.value()) if self.le_chk.isChecked() else None,
            mod_le_blend_pct=float(self.le_blend_spin.value()),
            mod_te_thickness_pct=float(self.te_spin.value()) if self.te_chk.isChecked() else None,
            mod_te_blend_pct=float(self.te_blend_spin.value()),
            mod_flap_deg=float(self.flap_spin.value()) if self.flap_chk.isChecked() else None,
            mod_flap_hinge_pct=float(self.flap_hinge_spin.value()),
        )

    def accept(self) -> None:  # noqa: D401
        if db.get_airfoil(self._conn, self._airfoil_id) is None:
            QMessageBox.warning(self, "Polar data setting", "Select an airfoil.")
            return
        try:
            plan = self.plan()
        except ValueError as exc:
            QMessageBox.warning(self, "Reynolds number", f"Invalid Reynolds number:\n{exc}")
            return
        if plan.turb_upper and not (0.0 < plan.turb_upper_pct <= 100.0):
            QMessageBox.warning(self, "Turbulator", "Upper turbulator position must be within 0..100 % of chord.")
            return
        if plan.turb_lower and not (0.0 < plan.turb_lower_pct <= 100.0):
            QMessageBox.warning(self, "Turbulator", "Lower turbulator position must be within 0..100 % of chord.")
            return
        if plan.mod_thickness_pct is not None and plan.mod_thickness_pct <= 0.0:
            QMessageBox.warning(self, "Maximum thickness", "Maximum thickness must be > 0 %.")
            return
        if (plan.mod_thickness_pos_pct is not None and not (1.0 <= plan.mod_thickness_pos_pct <= 99.0)) or (
            plan.mod_camber_pos_pct is not None and not (1.0 <= plan.mod_camber_pos_pct <= 99.0)
        ):
            QMessageBox.warning(self, "Peak position", "Thickness/camber peak position must be within 1..99 % of chord.")
            return
        if plan.mod_camber_pct is not None and plan.mod_camber_pct < 0.0:
            QMessageBox.warning(self, "Maximum camber", "Maximum camber must be >= 0 %.")
            return
        if plan.mod_le_radius_pct is not None and plan.mod_le_radius_pct <= 0.0:
            QMessageBox.warning(self, "Leading edge radius", "Leading edge radius factor must be > 0 %.")
            return
        if plan.mod_te_thickness_pct is not None and plan.mod_te_thickness_pct < 0.0:
            QMessageBox.warning(self, "Trailing edge", "Trailing edge thickness must be >= 0 %.")
            return
        super().accept()


class PolarType4Dialog(QDialog):
    """Type 4 setup dialog (8 configurable polars, alpha range, clip/re-elaborate)."""

    MAX_POLARS = 8

    def __init__(self, parent: QWidget | None, conn, current_airfoil_id: int | None = None) -> None:
        super().__init__(parent)
        self._conn = conn
        self.setWindowTitle("Drawing polar settings (type 4 - advanced users):")
        self.setMinimumWidth(900)

        root = QVBoxLayout(self)
        title = QLabel("Drawing polar settings (type 4 - advanced users):", self)
        f = QFont(title.font())
        f.setBold(True)
        f.setPointSize(f.pointSize() + 2)
        title.setFont(f)
        root.addWidget(title)
        root.addWidget(_small_label(
            "Each polar row has its own airfoil, Reynolds number, turbulator position and geometry "
            "modifications. Click “<- Set...” to edit a row.", self
        ))

        top = QHBoxLayout()
        self.btn_copy_from_first = QPushButton("Copy from Polar N.1 to all......", self)
        self.btn_copy_from_first.clicked.connect(self._copy_first_to_all)
        self.btn_cancel_all = QPushButton("Cancel on all the polars......", self)
        self.btn_cancel_all.clicked.connect(self._uncheck_all)
        top.addWidget(QLabel("Drawing", self))
        top.addWidget(self.btn_copy_from_first)
        top.addWidget(self.btn_cancel_all)
        top.addStretch(1)
        root.addLayout(top)

        box = QGroupBox("Polars to draw (up to 8):", self)
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(8)
        self._airfoils = db.list_airfoils(conn)
        ids = [int(a.id) for a in self._airfoils]
        cur_id = int(current_airfoil_id) if current_airfoil_id in ids else (ids[0] if ids else 0)
        self.plans: list[Type4PolarPlan] = []
        for i in range(self.MAX_POLARS):
            # Match the original example: row 1 plain, rows 2-4 with upper turbulator at 20/25/30 %.
            turb = i in (1, 2, 3)
            turb_pct = {0: 20.0, 1: 20.0, 2: 25.0, 3: 30.0}.get(i, 20.0)
            self.plans.append(Type4PolarPlan(
                airfoil_id=cur_id, reynolds=100000.0,
                turb_upper=turb, turb_upper_pct=turb_pct,
            ))
        self.row_checks: list[QCheckBox] = []
        self.row_summaries: list[QLabel] = []
        self.row_swatches: list[QLabel] = []
        self.row_buttons: list[QPushButton] = []
        for i in range(self.MAX_POLARS):
            chk = QCheckBox(f"Polar N.{i + 1}:", box)
            chk.setChecked(i == 0)
            swatch = QLabel(box)
            swatch.setFixedSize(24, 18)
            swatch.setStyleSheet(
                f"background-color: {TYPE4_COLORS[i % len(TYPE4_COLORS)]}; "
                "border: 1px solid #475569; border-radius: 2px;"
            )
            summary = QLabel(box)
            summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            summary.setMinimumWidth(360)
            btn = QPushButton("<- Set...", box)
            btn.setFixedWidth(96)
            btn.clicked.connect(lambda _checked=False, row=i: self._edit_row(row))
            grid.addWidget(chk, i, 0)
            grid.addWidget(swatch, i, 1)
            grid.addWidget(summary, i, 2)
            grid.addWidget(btn, i, 3)
            self.row_checks.append(chk)
            self.row_swatches.append(swatch)
            self.row_summaries.append(summary)
            self.row_buttons.append(btn)
        grid.setColumnStretch(2, 1)
        root.addWidget(box)

        alpha_box = QGroupBox("Alpha angle analysis:", self)
        ah = QHBoxLayout(alpha_box)
        self.alpha_lower_spin = _type4_spin(-30.0, 30.0, -8.0, 0.5, 2)
        self.alpha_upper_spin = _type4_spin(-30.0, 30.0, 13.0, 0.5, 2)
        self.alpha_step_spin = _type4_spin(0.05, 5.0, 0.5, 0.05, 2)
        for label, w in (("Lower alpha:", self.alpha_lower_spin),
                         ("Upper alpha:", self.alpha_upper_spin),
                         ("Step:", self.alpha_step_spin)):
            ah.addWidget(QLabel(label, alpha_box))
            ah.addWidget(w)
        ah.addStretch(1)
        root.addWidget(alpha_box)

        opts = QHBoxLayout()
        self.clip_grid_chk = QCheckBox("Clip the drawings into the grid", self)
        self.clip_grid_chk.setChecked(True)
        self.re_elaborate_chk = QCheckBox("Re-elaborate polars", self)
        self.re_elaborate_chk.setToolTip(
            "When checked, all modified/turbulator polars are re-computed with XFoil instead of reusing "
            "the current session's results (plain airfoils are also recomputed instead of using the database polar)."
        )
        opts.addWidget(self.clip_grid_chk)
        opts.addStretch(1)
        opts.addWidget(self.re_elaborate_chk)
        root.addLayout(opts)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.draw_btn = QPushButton("Draw", self)
        self.draw_btn.setDefault(True)
        self.draw_btn.setMinimumWidth(130)
        self.draw_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.setMinimumWidth(110)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.draw_btn)
        btn_row.addWidget(cancel_btn)
        btn_row.addStretch(1)
        root.addLayout(btn_row)
        self._update_all_summaries()

    def _summary_for(self, i: int) -> str:
        plan = self.plans[i]
        summary = db.get_airfoil(self._conn, plan.airfoil_id)
        name = summary.name if summary is not None else "(no airfoil)"
        thick = summary.max_thickness_pct if summary is not None else 0.0
        return f"{name} ({thick:.2f}%) at {plan.reynolds:,.0f} Re{type4_plan_suffix(plan)}"

    def _update_all_summaries(self) -> None:
        for i in range(self.MAX_POLARS):
            text = self._summary_for(i)
            self.row_summaries[i].setText(text)
            self.row_summaries[i].setToolTip(text)

    def _edit_row(self, row: int) -> None:
        dlg = PolarType4DataSettingDialog(self, self._conn, self.plans[row])
        dlg.setWindowTitle(f"Polar data setting — Polar N.{row + 1}")
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.plans[row] = dlg.plan()
            text = self._summary_for(row)
            self.row_summaries[row].setText(text)
            self.row_summaries[row].setToolTip(text)

    def _copy_first_to_all(self) -> None:
        first = self.plans[0]
        for i in range(1, self.MAX_POLARS):
            self.plans[i] = first
        self._update_all_summaries()

    def _uncheck_all(self) -> None:
        for chk in self.row_checks:
            chk.setChecked(False)

    def selected_plans(self) -> list[Type4PolarPlan]:
        return [self.plans[i] for i in range(self.MAX_POLARS) if self.row_checks[i].isChecked()]

    def request(self) -> Type4Request:
        rows = [i + 1 for i in range(self.MAX_POLARS) if self.row_checks[i].isChecked()]
        return Type4Request(
            plans=self.selected_plans(),
            alpha_start=float(self.alpha_lower_spin.value()),
            alpha_end=float(self.alpha_upper_spin.value()),
            alpha_step=float(self.alpha_step_spin.value()),
            clip_grid=bool(self.clip_grid_chk.isChecked()),
            re_elaborate=bool(self.re_elaborate_chk.isChecked()),
            rows=rows,
        )

    def accept(self) -> None:  # noqa: D401
        try:
            req = self.request()
        except ValueError as exc:
            QMessageBox.warning(self, "Type 4 polars", str(exc))
            return
        if not req.plans:
            QMessageBox.warning(self, "Type 4 polars", "Check at least one polar row.")
            return
        if req.alpha_start > req.alpha_end:
            QMessageBox.warning(self, "Alpha range", "Lower alpha must not exceed Upper alpha.")
            return
        if req.alpha_step <= 0.0:
            QMessageBox.warning(self, "Alpha range", "Alpha step must be > 0.")
            return
        for plan in req.plans:
            if db.get_airfoil(self._conn, plan.airfoil_id) is None:
                QMessageBox.warning(self, "Type 4 polars", "Every checked polar needs a valid airfoil.")
                return
            if not math.isfinite(plan.reynolds) or plan.reynolds < 100.0:
                QMessageBox.warning(self, "Type 4 polars", "Each polar needs a Reynolds number >= 100.")
                return
        super().accept()


class PolarType4ViewerDialog(QDialog):
    """Type 4 result window: 3 pages (Cl(Cd) | Cl,Cd(alpha) | Cl/Cd,Cm(alpha)) + legend + data grid."""

    TABLE_HEADERS = [
        "Polar", "Airfoil / setting", "Re", "Alpha °", "Cl", "Cd", "Cdp", "Cm", "Cl/Cd", "Top Xtr", "Bot Xtr",
    ]

    def __init__(
        self,
        parent: QWidget | None,
        conn,
        entries: list[Type4PlotEntry],
        *,
        alpha_range: tuple[float, float] | None = None,
        clip_grid: bool = True,
    ) -> None:
        super().__init__(parent)
        self._conn = conn
        self._entries = list(entries)
        self._alpha_range = (
            (float(alpha_range[0]), float(alpha_range[1])) if alpha_range is not None else None
        )
        self._clip_grid = bool(clip_grid)
        self._active_index = 0 if self._entries else -1
        self._updating_legend = False
        self._updating_table = False
        self._detached_windows: dict[str, DetachedPolarChart] = {}
        self._chart_data: dict[str, tuple[str, str, str, list[_ChartCurve]]] = {}
        self._ranged_keys: set[str] = set()

        self.setWindowTitle("Polars with free criteria — advanced (type 4)")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.resize(1380, 900)
        self.setMinimumSize(1080, 700)

        root = QVBoxLayout(self)
        header = QLabel("Polars with free criteria — advanced (type 4)", self)
        f = QFont(header.font())
        f.setBold(True)
        f.setPointSize(f.pointSize() + 4)
        header.setFont(f)
        root.addWidget(header)
        hint = QLabel(
            "Tip: double-click any chart to pop it out in its own window. "
            "Click a polar in the legend, a table row or directly on a curve to highlight it (thick line).",
            self,
        )
        hint.setStyleSheet("color: #667085;")
        hint.setWordWrap(True)
        root.addWidget(hint)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, 1)

        # ---------------- Left: legend ----------------
        left = QWidget(splitter)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        lv.addWidget(QLabel("Polars (click to highlight):", left))
        self.legend_list = QListWidget(left)
        self.legend_list.setMaximumWidth(420)
        self.legend_list.setWordWrap(True)
        self.legend_list.setToolTip("Click a polar to highlight it (thick line)")
        self.legend_list.currentRowChanged.connect(self._on_legend_row)
        lv.addWidget(self.legend_list, 1)

        # ---------------- Right: page navigation + charts + table ----------------
        right = QSplitter(Qt.Orientation.Vertical, splitter)
        top = QWidget(right)
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        nav = QHBoxLayout()
        self.page_buttons: list[QPushButton] = []
        page_labels = [
            "Page 1 — Cl(Cd)",
            "Page 2 — Cl(alpha) and Cd(alpha)",
            "Page 3 — Cl/Cd(alpha) and Cm(alpha)",
        ]
        for i, label in enumerate(page_labels):
            b = QPushButton(label, top)
            b.setCheckable(True)
            b.clicked.connect(lambda _checked=False, page=i: self._show_page(page))
            nav.addWidget(b)
            self.page_buttons.append(b)
        nav.addStretch(1)
        tv.addLayout(nav)

        self.pages = QStackedWidget(top)
        # Page 0: drag polar
        self.drag_plot = self._make_plot("drag", "Drag polar — Cl vs Cd", "Cd", "Cl")
        p0 = QWidget(self.pages)
        l0 = QVBoxLayout(p0)
        l0.setContentsMargins(0, 0, 0, 0)
        l0.addWidget(self.drag_plot)
        self.pages.addWidget(p0)
        # Page 1: Cl(alpha) and Cd(alpha)
        p1 = QWidget(self.pages)
        g1 = QGridLayout(p1)
        g1.setContentsMargins(0, 0, 0, 0)
        g1.setSpacing(6)
        self.lift_plot = self._make_plot("lift", "Lift curve — Cl vs Alpha", "Alpha (°)", "Cl")
        self.cd_plot = self._make_plot("cd", "Drag curve — Cd vs Alpha", "Alpha (°)", "Cd")
        g1.addWidget(self.lift_plot, 0, 0)
        g1.addWidget(self.cd_plot, 0, 1)
        self.pages.addWidget(p1)
        # Page 2: Cl/Cd(alpha) and Cm(alpha)
        p2 = QWidget(self.pages)
        g2 = QGridLayout(p2)
        g2.setContentsMargins(0, 0, 0, 0)
        g2.setSpacing(6)
        self.glide_plot = self._make_plot("glide", "Glide ratio — Cl/Cd vs Alpha", "Alpha (°)", "Cl/Cd")
        self.moment_plot = self._make_plot("moment", "Moment curve — Cm vs Alpha", "Alpha (°)", "Cm")
        g2.addWidget(self.glide_plot, 0, 0)
        g2.addWidget(self.moment_plot, 0, 1)
        self.pages.addWidget(p2)
        tv.addWidget(self.pages, 1)
        self._show_page(0)

        bottom = QWidget(right)
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 4, 0, 0)
        self.table = QTableWidget(0, len(self.TABLE_HEADERS), bottom)
        self.table.setHorizontalHeaderLabels(self.TABLE_HEADERS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        for i, w in enumerate([80, 230, 85, 68, 78, 90, 90, 78, 75, 72, 72]):
            self.table.setColumnWidth(i, w)
        self.table.setToolTip("Click any row to highlight that polar (thick line)")
        self.table.cellClicked.connect(self._on_table_clicked)
        bv.addWidget(self.table, 1)

        right.addWidget(top)
        right.addWidget(bottom)
        right.setSizes([560, 260])
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([360, 1020])
        splitter.setStretchFactor(1, 1)

        footer = QHBoxLayout()
        self.status_label = QLabel("", self)
        self.status_label.setStyleSheet("color: #1d4ed8;")
        self.status_label.setWordWrap(True)
        footer.addWidget(self.status_label, 1)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)
        self._refresh_all()

    # ------------------------------------------------------------ helpers --
    def _make_plot(self, kind: str, title: str, xlabel: str, ylabel: str) -> _ChartPlotWidget:
        pw = _ChartPlotWidget(on_double_click=lambda k=kind: self._detach_chart(k), background="w")
        pw.setTitle(title, color="#1f2933", size="10pt")
        pw.setLabel("bottom", xlabel)
        pw.setLabel("left", ylabel)
        pw.showGrid(x=True, y=True, alpha=0.22)
        pw.hideButtons()
        pw.getAxis("bottom").enableAutoSIPrefix(False)
        pw.getAxis("left").enableAutoSIPrefix(False)
        return pw

    def _plot_map(self) -> dict[str, _ChartPlotWidget]:
        return {
            "drag": self.drag_plot,
            "lift": self.lift_plot,
            "cd": self.cd_plot,
            "glide": self.glide_plot,
            "moment": self.moment_plot,
        }

    def _chart_meta(self) -> dict[str, tuple[str, str, str]]:
        return {
            "drag": ("Drag polar — Cl vs Cd", "Cd", "Cl"),
            "lift": ("Lift curve — Cl vs Alpha", "Alpha (°)", "Cl"),
            "cd": ("Drag curve — Cd vs Alpha", "Alpha (°)", "Cd"),
            "glide": ("Glide ratio — Cl/Cd vs Alpha", "Alpha (°)", "Cl/Cd"),
            "moment": ("Moment curve — Cm vs Alpha", "Alpha (°)", "Cm"),
        }

    def _show_page(self, index: int) -> None:
        if not (0 <= index < self.pages.count()):
            return
        self.pages.setCurrentIndex(index)
        for i, b in enumerate(self.page_buttons):
            b.setChecked(i == index)
            b.setEnabled(i != index)

    def _points_in_range(self, polar: Polar) -> list:
        lo, hi = self._alpha_range if self._alpha_range is not None else (-1e9, 1e9)
        return sorted(
            (p for p in polar.points if lo - 1e-9 <= p.alpha <= hi + 1e-9),
            key=lambda p: p.alpha,
        )

    def _series(self) -> dict[str, list[_ChartCurve]]:
        curves: dict[str, list[_ChartCurve]] = {k: [] for k in self._plot_map()}
        for idx, entry in enumerate(self._entries):
            pts = self._points_in_range(entry.polar)
            drag_x: list[float] = []
            drag_y: list[float] = []
            lift_x: list[float] = []
            lift_y: list[float] = []
            cd_x: list[float] = []
            cd_y: list[float] = []
            glide_x: list[float] = []
            glide_y: list[float] = []
            moment_x: list[float] = []
            moment_y: list[float] = []
            for p in pts:
                if p.cl is not None and p.cd is not None:
                    drag_x.append(float(p.cd))
                    drag_y.append(float(p.cl))
                    lift_x.append(float(p.alpha))
                    lift_y.append(float(p.cl))
                    cd_x.append(float(p.alpha))
                    cd_y.append(float(p.cd))
                    if p.cd > 1e-12:
                        glide_x.append(float(p.alpha))
                        glide_y.append(float(p.cl / p.cd))
                if p.cm is not None:
                    moment_x.append(float(p.alpha))
                    moment_y.append(float(p.cm))
            label = f"{entry.label} — {entry.description}"
            for key, xs, ys in (
                ("drag", drag_x, drag_y),
                ("lift", lift_x, lift_y),
                ("cd", cd_x, cd_y),
                ("glide", glide_x, glide_y),
                ("moment", moment_x, moment_y),
            ):
                curves[key].append(_ChartCurve(idx, label, entry.color, xs, ys))
        return curves

    # ----------------------------------------------------------- refresh --
    def _refresh_all(self) -> None:
        if self._entries and not (0 <= self._active_index < len(self._entries)):
            self._active_index = 0
        active_idx = self._active_index
        active = self._entries[active_idx] if 0 <= active_idx < len(self._entries) else None
        plots = self._plot_map()
        meta = self._chart_meta()
        curves_by_key = self._series()
        for key, pw in plots.items():
            pw.clear()
            for curve in curves_by_key[key]:
                if not curve.x:
                    continue
                is_active = curve.polar_id == active_idx
                width = 4.4 if is_active else 1.7
                item = pw.plot(curve.x, curve.y, pen=pg.mkPen(curve.color, width=width))
                item.setZValue(20 if is_active else 5)
                try:
                    item.sigClicked.connect(
                        lambda *args, i=int(curve.polar_id): self._select_entry(i)
                    )
                except Exception:  # noqa: BLE001
                    pass
            if not self._clip_grid:
                self._ranged_keys.discard(key)
            if self._clip_grid or key not in self._ranged_keys:
                if pw.plotItem.listDataItems():
                    pw.autoRange()
                self._ranged_keys.add(key)
        self._chart_data = {
            key: (meta[key][0], meta[key][1], meta[key][2], curves_by_key[key])
            for key in plots
        }

        # Legend
        self._updating_legend = True
        self.legend_list.clear()
        active_row = -1
        for idx, entry in enumerate(self._entries):
            is_active = idx == active_idx
            item = QListWidgetItem(("➤ " if is_active else "● ") + f"{entry.label} — {entry.description}")
            item.setForeground(QBrush(QColor(entry.color)))
            item.setToolTip(entry.description)
            if is_active:
                f = QFont(item.font())
                f.setBold(True)
                item.setFont(f)
                active_row = idx
            self.legend_list.addItem(item)
        if active_row >= 0:
            self.legend_list.setCurrentRow(active_row)
        self._updating_legend = False

        self._sync_detached_windows()
        self._fill_table(active_idx)
        rng_text = (
            f"alpha {self._alpha_range[0]:g}…{self._alpha_range[1]:g}°"
            if self._alpha_range is not None else "all alpha"
        )
        self.status_label.setText(
            f"{len(self._entries)} polar(s) · {rng_text} · clip to grid {'on' if self._clip_grid else 'off'}"
            + (f" · highlighted: {active.label}" if active is not None else "")
        )

    def _fill_table(self, active_idx: int) -> None:
        bold = QFont(self.table.font())
        bold.setBold(True)
        self._updating_table = True
        try:
            self.table.setUpdatesEnabled(False)
            rows: list[tuple[int, Type4PlotEntry, object]] = []
            for idx, entry in enumerate(self._entries):
                for p in self._points_in_range(entry.polar):
                    rows.append((idx, entry, p))
            self.table.setRowCount(len(rows))
            for r, (idx, entry, p) in enumerate(rows):
                is_active = idx == active_idx
                ld = p.cl / p.cd if (p.cl is not None and p.cd is not None and p.cd > 1e-12) else None
                values = [
                    ("➤ " if is_active else "") + entry.label,
                    entry.description,
                    f"{entry.reynolds:,.0f}",
                    _fmt(p.alpha, 1),
                    _fmt(p.cl, 4),
                    _fmt(p.cd, 5),
                    _fmt(p.cdp, 5),
                    _fmt(p.cm, 4),
                    _fmt(ld, 2),
                    _fmt(p.top_xtr, 4),
                    _fmt(p.bot_xtr, 4),
                ]
                for c, v in enumerate(values):
                    item = QTableWidgetItem(v)
                    if 2 <= c <= 10:
                        item.setTextAlignment(int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
                    item.setData(Qt.ItemDataRole.UserRole, idx)
                    if is_active:
                        item.setFont(bold)
                    self.table.setItem(r, c, item)
        finally:
            self.table.setUpdatesEnabled(True)
            self._updating_table = False

    # --------------------------------------------------------- selection --
    def _select_entry(self, index: int) -> None:
        if not (0 <= index < len(self._entries)):
            return
        if int(index) == self._active_index:
            return
        self._active_index = int(index)
        self._refresh_all()

    def _on_legend_row(self, row: int) -> None:
        if self._updating_legend or row < 0:
            return
        self._select_entry(row)

    def _on_table_clicked(self, row: int, _column: int = 0) -> None:
        if self._updating_table:
            return
        item = self.table.item(int(row), 0)
        if item is None:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is not None:
            self._select_entry(int(idx))

    # ------------------------------------------------- chart pop-out etc --
    def _detach_chart(self, kind: str) -> None:
        data = self._chart_data.get(kind)
        if data is None:
            return
        title, xlabel, ylabel, curves = data
        win = self._detached_windows.get(kind)
        if win is None:
            win = DetachedPolarChart(
                None, title, xlabel, ylabel, curves, self._active_index,
                on_polar_clicked=self._select_entry,
            )
            self._detached_windows[kind] = win
            win.finished.connect(lambda _result=0, k=kind: self._detached_windows.pop(k, None))
            win.showMaximized()
            win.raise_()
            win.activateWindow()
        else:
            win.set_curves(curves, self._active_index)
            win.showMaximized()
            win.raise_()
            win.activateWindow()

    def _sync_detached_windows(self) -> None:
        for kind, win in list(self._detached_windows.items()):
            data = self._chart_data.get(kind)
            if data is None or not win.isVisible():
                continue
            win.set_curves(data[3], self._active_index)

    def closeEvent(self, event) -> None:  # noqa: N802
        for win in list(self._detached_windows.values()):
            try:
                win.close()
            except Exception:  # noqa: BLE001
                pass
        self._detached_windows.clear()
        super().closeEvent(event)


# --------------------------------------------------------------------------- #
# Main View / Compare Polars viewer
# --------------------------------------------------------------------------- #
class PolarViewerDialog(QDialog):
    """Interactive multi-chart polar viewer with tree selection, table and exports."""

    TABLE_HEADERS = [
        "Airfoil", "Polar", "Re", "Type", "Source", "Alpha °", "Cl", "Cd", "Cdp", "Cm", "Top Xtr", "Bot Xtr",
    ]

    def __init__(
        self,
        parent: QWidget | None,
        conn,
        airfoil_id: int | None = None,
        *,
        initial_mode: str = "type1",
        initial_polar_ids: list[int] | None = None,
        alpha_range: tuple[float, float] | None = None,
        xfoil_exe: str | Path | None = None,
        settings_path: str | Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._conn = conn
        self._initial_airfoil_id = int(airfoil_id) if airfoil_id is not None else None
        self._initial_mode = initial_mode
        self._initial_polar_ids = [int(pid) for pid in (initial_polar_ids or [])]
        self._initial_alpha_range = alpha_range
        self._xfoil_exe = Path(xfoil_exe) if xfoil_exe else xfoil_exe_path()
        self._settings_path = Path(settings_path) if settings_path else xfoil_settings_path()
        self._airfoils = db.list_airfoils(conn)
        self._summary_by_id = {a.id: a for a in self._airfoils}
        counts: dict[int, int] = {}
        for r in conn.execute("SELECT airfoil_id, COUNT(*) FROM polars GROUP BY airfoil_id").fetchall():
            counts[int(r[0])] = int(r[1])
        self._polar_counts = counts
        self._airfoil_items: dict[int, QTreeWidgetItem] = {}
        self._children_loaded: set[int] = set()
        self._polar_summaries: dict[int, db.PolarSummary] = {}
        self._polar_items: dict[int, QTreeWidgetItem] = {}
        self._polar_cache: dict[int, Polar] = {}
        self._selected_polars: list[Polar] = []
        self._updating_tree = False
        self._updating_combo = False
        self._updating_legend = False
        self._updating_table = False
        self._table_click_in_progress = False
        self._chart_data: dict[str, tuple[str, str, str, list[_ChartCurve]]] = {}
        self._detached_windows: dict[str, DetachedPolarChart] = {}
        self._plotted_truncated = False

        mode_titles = {
            "type1": "Drawing polars — selected airfoil vs different Re (type 1)",
            "direct": "Direct drawing of polars for selected airfoil (type 1)",
            "type2": "Drawing polars — different airfoils vs the same Re (type 2)",
            "type3": "Drawing polars — same airfoil vs different alpha variants (type 3)",
            "advanced": "Drawing polars — free criteria, advanced (type 4)",
        }
        self.setWindowTitle(mode_titles.get(initial_mode, mode_titles["type1"]))
        # Standard top-level window frame with Minimize + Maximize + Close buttons.
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.resize(1400, 900)
        self.setMinimumSize(1080, 700)

        root = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, 1)

        # ---------------- Left selection panel ----------------
        left = QWidget(splitter)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        lv.addWidget(QLabel("Airfoils & polars (check curves to overlay):", left))
        self.filter_edit = QLineEdit(left)
        self.filter_edit.setPlaceholderText("Filter airfoils by name…")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._filter_tree)
        lv.addWidget(self.filter_edit)
        self.tree = QTreeWidget(left)
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.itemExpanded.connect(self._on_item_expanded)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.tree.currentItemChanged.connect(lambda *_: self._update_table())
        lv.addWidget(self.tree, 1)

        sel_row = QHBoxLayout()
        self.btn_select_visible = QPushButton("Select all shown", left)
        self.btn_select_visible.clicked.connect(self._select_all_visible)
        self.btn_clear_sel = QPushButton("Clear selection", left)
        self.btn_clear_sel.clicked.connect(self._clear_selection)
        sel_row.addWidget(self.btn_select_visible)
        sel_row.addWidget(self.btn_clear_sel)
        lv.addLayout(sel_row)

        alpha_row = QHBoxLayout()
        self.limit_alpha_chk = QCheckBox("Limit alpha:", left)
        self.alpha_min_spin = QDoubleSpinBox(left)
        self.alpha_min_spin.setRange(-60.0, 60.0)
        self.alpha_min_spin.setDecimals(1)
        self.alpha_min_spin.setValue(-8.0)
        self.alpha_max_spin = QDoubleSpinBox(left)
        self.alpha_max_spin.setRange(-60.0, 60.0)
        self.alpha_max_spin.setDecimals(1)
        self.alpha_max_spin.setValue(13.0)
        alpha_row.addWidget(self.limit_alpha_chk)
        alpha_row.addWidget(self.alpha_min_spin)
        alpha_row.addWidget(QLabel("…", left))
        alpha_row.addWidget(self.alpha_max_spin)
        lv.addLayout(alpha_row)

        lv.addWidget(QLabel("Legend / selected curves:", left))
        self.legend_list = QListWidget(left)
        self.legend_list.setMaximumHeight(150)
        self.legend_list.setToolTip("Click a curve to select/highlight it (thick line)")
        self.legend_list.currentRowChanged.connect(self._on_legend_row_changed)
        lv.addWidget(self.legend_list)

        # ---------------- Right charts + table ----------------
        right = QSplitter(Qt.Orientation.Vertical, splitter)
        charts = QWidget(right)
        cg = QGridLayout(charts)
        cg.setContentsMargins(0, 0, 0, 0)
        cg.setSpacing(6)
        chart_hint = QLabel("Tip: double-click any chart to pop it out in its own window (minimize / maximize / restore supported).", charts)
        chart_hint.setStyleSheet("color: #667085;")
        cg.addWidget(chart_hint, 0, 0, 1, 2)
        self.drag_plot = self._make_plot("drag", "Drag polar — Cl vs Cd", "Cd", "Cl")
        self.lift_plot = self._make_plot("lift", "Lift curve — Cl vs Alpha", "Alpha (°)", "Cl")
        self.moment_plot = self._make_plot("moment", "Moment curve — Cm vs Alpha", "Alpha (°)", "Cm")
        self.glide_plot = self._make_plot("glide", "Glide ratio — Cl/Cd vs Alpha", "Alpha (°)", "Cl/Cd")
        cg.addWidget(self.drag_plot, 1, 0)
        cg.addWidget(self.lift_plot, 1, 1)
        cg.addWidget(self.moment_plot, 2, 0)
        cg.addWidget(self.glide_plot, 2, 1)

        bottom = QWidget(right)
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 4, 0, 0)
        table_row = QHBoxLayout()
        table_row.addWidget(QLabel("Selected polar (thick line):", bottom))
        self.table_combo = QComboBox(bottom)
        self.table_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.table_combo.setMinimumWidth(220)
        self.table_combo.currentIndexChanged.connect(self._on_table_combo_changed)
        table_row.addWidget(self.table_combo, 1)
        self.btn_calc = QPushButton("Calculate New Polar…", bottom)
        self.btn_calc.clicked.connect(self._open_calculate_dialog)
        self.btn_import = QPushButton("Import .POL…", bottom)
        self.btn_import.clicked.connect(self._import_dialog)
        self.btn_export_pol = QPushButton("Export .POL…", bottom)
        self.btn_export_pol.clicked.connect(lambda: self._export_dialog("pol"))
        self.btn_export_csv = QPushButton("Export .CSV…", bottom)
        self.btn_export_csv.clicked.connect(lambda: self._export_dialog("csv"))
        self.btn_delete = QPushButton("Delete Polar…", bottom)
        self.btn_delete.clicked.connect(self._delete_dialog)
        for b in (self.btn_calc, self.btn_import, self.btn_export_pol, self.btn_export_csv, self.btn_delete):
            table_row.addWidget(b)
        bv.addLayout(table_row)

        self.table = QTableWidget(0, len(self.TABLE_HEADERS), bottom)
        self.table.setHorizontalHeaderLabels(self.TABLE_HEADERS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        # Exactly ONE selected row (pink) at a time — the row matches the thick polar curve.
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        widths = [140, 190, 85, 48, 75, 70, 75, 90, 90, 80, 75, 75]
        for i, w in enumerate(widths):
            self.table.setColumnWidth(i, w)
        self.table.setToolTip(
            "Data for all currently plotted polars — click any row to select that polar "
            "(its curve becomes thick and its rows are marked with ➤)."
        )
        self.table.cellClicked.connect(self._on_table_cell_clicked)
        self.table.currentCellChanged.connect(self._on_table_current_cell_changed)
        bv.addWidget(self.table, 1)

        right.addWidget(charts)
        right.addWidget(bottom)
        right.setSizes([560, 260])
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([340, 1040])
        splitter.setStretchFactor(1, 1)

        footer = QHBoxLayout()
        self.status_label = QLabel("", self)
        self.status_label.setStyleSheet("color: #1d4ed8;")
        self.status_label.setWordWrap(True)
        footer.addWidget(self.status_label, 1)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

        self.limit_alpha_chk.toggled.connect(lambda *_: self._refresh_selected())
        self.alpha_min_spin.valueChanged.connect(lambda *_: self._on_alpha_filter_changed())
        self.alpha_max_spin.valueChanged.connect(lambda *_: self._on_alpha_filter_changed())

        self._build_tree()
        self._apply_initial_selection()

    # ------------------------------------------------------------ building --
    def _make_plot(self, kind: str, title: str, xlabel: str, ylabel: str) -> _ChartPlotWidget:
        pw = _ChartPlotWidget(on_double_click=lambda k=kind: self._detach_chart(k), background="w")
        pw.setTitle(title, color="#1f2933", size="10pt")
        pw.setLabel("bottom", xlabel)
        pw.setLabel("left", ylabel)
        pw.showGrid(x=True, y=True, alpha=0.22)
        pw.hideButtons()
        pw.getAxis("bottom").enableAutoSIPrefix(False)
        pw.getAxis("left").enableAutoSIPrefix(False)
        return pw

    def _build_tree(self) -> None:
        self._updating_tree = True
        self.tree.clear()
        self._airfoil_items.clear()
        self._polar_items.clear()
        self._children_loaded.clear()
        self._polar_summaries.clear()
        for a in self._airfoils:
            n = self._polar_counts.get(a.id, 0)
            text = f"{a.name}  [{n} polar{'s' if n != 1 else ''}]" if n else a.name
            item = QTreeWidgetItem([text])
            item.setData(0, Qt.ItemDataRole.UserRole, ("airfoil", int(a.id)))
            flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            if n > 0:
                flags |= Qt.ItemFlag.ItemIsUserCheckable
                item.setCheckState(0, Qt.CheckState.Unchecked)
            item.setFlags(flags)
            if n > 0:
                item.addChild(QTreeWidgetItem(["…"]))  # lazy-load placeholder
            self.tree.addTopLevelItem(item)
            self._airfoil_items[a.id] = item
        self._updating_tree = False

    def _ensure_children(self, airfoil_item: QTreeWidgetItem) -> bool:
        airfoil_id = int(airfoil_item.data(0, Qt.ItemDataRole.UserRole)[1])
        if airfoil_id in self._children_loaded:
            return True
        summaries = db.list_polars(self._conn, airfoil_id)
        self._updating_tree = True
        airfoil_item.takeChildren()
        for s in summaries:
            label = f"Re {s.reynolds:,.0f} · Type {s.polar_type} · {s.source} · {s.point_count} pts"
            child = QTreeWidgetItem([label])
            child.setData(0, Qt.ItemDataRole.UserRole, ("polar", int(s.id), int(airfoil_id)))
            child.setFlags(
                Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable
            )
            child.setCheckState(0, Qt.CheckState.Unchecked)
            if s.is_custom:
                child.setForeground(0, QBrush(QColor("#1d4ed8")))
            airfoil_item.addChild(child)
            self._polar_summaries[s.id] = s
            self._polar_items[s.id] = child
        self._children_loaded.add(airfoil_id)
        self._updating_tree = False
        return True

    def _on_item_expanded(self, item: QTreeWidgetItem) -> None:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if data and data[0] == "airfoil":
            self._ensure_children(item)

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._updating_tree:
            return
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return
        if data[0] == "airfoil":
            airfoil_id = int(data[1])
            self._ensure_children(item)
            checked = item.checkState(0) == Qt.CheckState.Checked
            self._updating_tree = True
            for i in range(item.childCount()):
                child = item.child(i)
                if child.data(0, Qt.ItemDataRole.UserRole):
                    child.setCheckState(0, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            self._updating_tree = False
            self._refresh_selected()
        elif data[0] == "polar":
            parent = item.parent()
            if parent is not None:
                states = [parent.child(i).checkState(0) for i in range(parent.childCount()) if parent.child(i).data(0, Qt.ItemDataRole.UserRole)]
                checked_count = sum(1 for s in states if s == Qt.CheckState.Checked)
                self._updating_tree = True
                if checked_count == 0:
                    parent.setCheckState(0, Qt.CheckState.Unchecked)
                elif checked_count == len(states):
                    parent.setCheckState(0, Qt.CheckState.Checked)
                else:
                    parent.setCheckState(0, Qt.CheckState.PartiallyChecked)
                self._updating_tree = False
            self._refresh_selected()

    def _apply_initial_selection(self) -> None:
        if self._initial_polar_ids:
            self._apply_explicit_polar_selection()
            return
        aid = self._initial_airfoil_id
        if aid is None or aid not in self._airfoil_items:
            self._refresh_selected()
            self.status_label.setText("Select an airfoil/polar in the tree to plot curves.")
            return
        item = self._airfoil_items[aid]
        self.tree.setCurrentItem(item)
        if aid not in self._polar_counts:
            self._refresh_selected()
            self.status_label.setText(
                "This airfoil has no polars yet — use “Calculate New Polar…” or import a .pol file."
            )
            return
        self._ensure_children(item)
        self._updating_tree = True
        selected: list[int] = []
        summaries = [s for s in self._polar_summaries.values() if s.airfoil_id == aid and s.point_count > 0]
        mode = self._initial_mode
        if mode in ("type1", "direct", "re"):
            by_re = {round(s.reynolds): s for s in summaries if s.source == "legacy"}
            for re_val in DEFAULT_RE_SUBSET:
                s = by_re.get(round(re_val))
                if s is not None:
                    selected.append(s.id)
            if not selected:
                selected = [s.id for s in summaries[:8]]
        elif mode == "type2":
            subsets = [s for s in summaries if abs(s.reynolds - 100000.0) < 1.0] or [s for s in summaries if abs(s.reynolds - 150000.0) < 1.0]
            selected = [s.id for s in (subsets or summaries)[:1]]
            self.status_label.setText("Check additional airfoils in the tree to compare different airfoils at the same Reynolds number.")
        elif mode == "type3":
            by_re = {round(s.reynolds): s for s in summaries if s.source == "legacy"}
            for re_val in (30000.0, 60000.0, 90000.0, 120000.0, 150000.0):
                s = by_re.get(round(re_val))
                if s is not None:
                    selected.append(s.id)
            if not selected:
                selected = [s.id for s in summaries[:5]]
            self.limit_alpha_chk.setChecked(True)
        else:  # advanced
            selected = [s.id for s in summaries[:10]]
        for pid in selected:
            child = self._polar_items.get(pid)
            if child is not None:
                child.setCheckState(0, Qt.CheckState.Checked)
        if selected and item.childCount():
            checked = sum(1 for pid in selected if self._polar_items.get(pid) is not None)
            total = sum(1 for s in summaries if s.id in self._polar_items)
            if checked and checked == total:
                item.setCheckState(0, Qt.CheckState.Checked)
            elif checked:
                item.setCheckState(0, Qt.CheckState.PartiallyChecked)
        self._updating_tree = False
        self._refresh_selected()

    def _apply_explicit_polar_selection(self) -> None:
        """Select exactly the given polar ids (used by the Type 2 setup dialog)."""
        summaries: list[db.PolarSummary] = []
        for pid in self._initial_polar_ids:
            s = db.get_polar_summary(self._conn, pid)
            if s is not None and s.point_count > 0:
                summaries.append(s)
        by_airfoil: dict[int, list[int]] = {}
        for s in summaries:
            by_airfoil.setdefault(int(s.airfoil_id), []).append(int(s.id))
        first_item: QTreeWidgetItem | None = None
        for aid in by_airfoil:
            item = self._airfoil_items.get(aid)
            if item is None or aid not in self._polar_counts:
                continue
            if first_item is None:
                first_item = item
            self._ensure_children(item)
        self._updating_tree = True
        for aid, pids in by_airfoil.items():
            item = self._airfoil_items.get(aid)
            if item is None:
                continue
            for pid in pids:
                child = self._polar_items.get(pid)
                if child is not None:
                    child.setCheckState(0, Qt.CheckState.Checked)
            states = [
                item.child(i).checkState(0)
                for i in range(item.childCount())
                if item.child(i).data(0, Qt.ItemDataRole.UserRole)
            ]
            checked = sum(1 for s in states if s == Qt.CheckState.Checked)
            if states and checked == len(states):
                item.setCheckState(0, Qt.CheckState.Checked)
            elif checked:
                item.setCheckState(0, Qt.CheckState.PartiallyChecked)
            else:
                item.setCheckState(0, Qt.CheckState.Unchecked)
        self._updating_tree = False
        if self._initial_alpha_range is not None:
            lo, hi = float(self._initial_alpha_range[0]), float(self._initial_alpha_range[1])
            widgets = (self.limit_alpha_chk, self.alpha_min_spin, self.alpha_max_spin)
            for w in widgets:
                w.blockSignals(True)
            self.alpha_min_spin.setValue(lo)
            self.alpha_max_spin.setValue(hi)
            self.limit_alpha_chk.setChecked(True)
            for w in widgets:
                w.blockSignals(False)
        if first_item is not None:
            self.tree.setCurrentItem(first_item)
            self.tree.scrollToItem(first_item)
        self._refresh_selected()

    def _filter_tree(self, text: str) -> None:
        q = text.strip().lower()
        for a in self._airfoils:
            item = self._airfoil_items.get(a.id)
            if item is not None:
                item.setHidden(bool(q) and q not in a.name.lower())

    def _select_all_visible(self) -> None:
        self._updating_tree = True
        for a in self._airfoils:
            item = self._airfoil_items.get(a.id)
            if item is None or item.isHidden() or a.id not in self._polar_counts:
                continue
            self._ensure_children(item)
            if item.checkState(0) != Qt.CheckState.Checked:
                item.setCheckState(0, Qt.CheckState.Checked)
            for i in range(item.childCount()):
                child = item.child(i)
                if child.data(0, Qt.ItemDataRole.UserRole):
                    child.setCheckState(0, Qt.CheckState.Checked)
        self._updating_tree = False
        self._refresh_selected()

    def _clear_selection(self) -> None:
        self._updating_tree = True
        for aid, item in self._airfoil_items.items():
            if aid in self._children_loaded:
                for i in range(item.childCount()):
                    child = item.child(i)
                    if child.data(0, Qt.ItemDataRole.UserRole):
                        child.setCheckState(0, Qt.CheckState.Unchecked)
            if item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                item.setCheckState(0, Qt.CheckState.Unchecked)
        self._updating_tree = False
        self._refresh_selected()

    # ----------------------------------------------------------- selection --
    def _checked_polar_ids(self) -> list[int]:
        ids = [pid for pid, item in self._polar_items.items() if item.checkState(0) == Qt.CheckState.Checked]
        ids.sort(key=lambda pid: (self._polar_summaries[pid].airfoil_name.lower(), self._polar_summaries[pid].reynolds, self._polar_summaries[pid].polar_type, pid))
        return ids

    def selected_polar_ids(self) -> list[int]:
        return [p.id for p in self._selected_polars if p.id is not None]

    def _alpha_range(self) -> tuple[float, float] | None:
        if not self.limit_alpha_chk.isChecked():
            return None
        lo, hi = float(self.alpha_min_spin.value()), float(self.alpha_max_spin.value())
        if lo > hi:
            lo, hi = hi, lo
        return lo, hi

    def _filtered_points(self, polar: Polar):
        rng = self._alpha_range()
        pts = sorted(polar.points, key=lambda p: p.alpha)
        if rng is None:
            return pts
        return [p for p in pts if rng[0] - 1e-9 <= p.alpha <= rng[1] + 1e-9]

    def _on_alpha_filter_changed(self) -> None:
        if self.limit_alpha_chk.isChecked():
            self._refresh_selected()

    def _refresh_selected(self) -> None:
        ids = self._checked_polar_ids()
        truncated = len(ids) > MAX_PLOT_POLARS
        ids = ids[:MAX_PLOT_POLARS]
        polars: list[Polar] = []
        for pid in ids:
            if pid not in self._polar_cache:
                loaded = db.load_polar(self._conn, pid)
                if loaded is not None:
                    self._polar_cache[pid] = loaded
            p = self._polar_cache.get(pid)
            if p is not None and p.points:
                polars.append(p)
        self._selected_polars = polars
        self._plot_polars(polars, truncated)
        self._update_table_combo(polars)
        self._update_table()

    def _plot_polars(self, polars: list[Polar], truncated: bool = False) -> None:
        self._plotted_truncated = truncated
        plots = {"drag": self.drag_plot, "lift": self.lift_plot, "moment": self.moment_plot, "glide": self.glide_plot}
        for pw in plots.values():
            pw.clear()
        active_id = self.table_combo.currentData()
        ids = [p.id for p in polars]
        if active_id not in ids:
            active_id = ids[0] if ids else None
        active_index = ids.index(active_id) if active_id in ids else -1
        curves: dict[str, list[_ChartCurve]] = {k: [] for k in plots}
        rng = self._alpha_range()
        self._updating_legend = True
        self.legend_list.clear()
        for i, polar in enumerate(polars):
            color = POLAR_PALETTE[i % len(POLAR_PALETTE)]
            is_active = polar.id == active_id
            # The selected polar pops out as a thick line; other lines get thinner.
            width = 4.4 if is_active else (1.6 if active_id is not None else 2.0)
            pen = pg.mkPen(color, width=width)
            label = polar_label(polar)
            pts = self._filtered_points(polar)
            drag = [(float(p.cd), float(p.cl)) for p in pts if p.cd is not None and p.cl is not None and p.cd > 1e-12]
            lift = [(float(p.alpha), float(p.cl)) for p in pts if p.cl is not None]
            moment = [(float(p.alpha), float(p.cm)) for p in pts if p.cm is not None]
            glide: list[tuple[float, float]] = []
            for a, ld in glide_ratio_points(polar):
                if rng is None or rng[0] - 1e-9 <= a <= rng[1] + 1e-9:
                    glide.append((float(a), float(ld)))
            for kind, data in (("drag", drag), ("lift", lift), ("moment", moment), ("glide", glide)):
                if not data:
                    continue
                xs = [d[0] for d in data]
                ys = [d[1] for d in data]
                item = plots[kind].plot(xs, ys, pen=pen)
                item.setZValue(20 if is_active else 5)
                try:
                    item.sigClicked.connect(lambda *args, pid=polar.id: self._select_active_polar(pid))
                except Exception:  # noqa: BLE001
                    pass
                curves[kind].append(_ChartCurve(polar.id, label, color, xs, ys))
            entry = QListWidgetItem(("➤ " if is_active else "● ") + label)
            entry.setForeground(QBrush(QColor(color)))
            if is_active:
                ef = QFont(entry.font())
                ef.setBold(True)
                entry.setFont(ef)
            self.legend_list.addItem(entry)
        if 0 <= active_index < self.legend_list.count():
            self.legend_list.setCurrentRow(active_index)
        self._updating_legend = False
        for pw in plots.values():
            if pw.plotItem.listDataItems():
                pw.autoRange()
        self._chart_data = {
            "drag": ("Drag polar — Cl vs Cd", "Cd", "Cl", curves["drag"]),
            "lift": ("Lift curve — Cl vs Alpha", "Alpha (°)", "Cl", curves["lift"]),
            "moment": ("Moment curve — Cm vs Alpha", "Alpha (°)", "Cm", curves["moment"]),
            "glide": ("Glide ratio — Cl/Cd vs Alpha", "Alpha (°)", "Cl/Cd", curves["glide"]),
        }
        self._sync_detached_windows()
        active_polar = next((p for p in polars if p.id == active_id), None)
        if not polars:
            self.status_label.setText("No polar selected — check one or more polars in the tree (or calculate/import one).")
        else:
            total_pts = sum(len(self._filtered_points(p)) for p in polars)
            msg = f"{len(polars)} polar curve(s) plotted · {total_pts} points"
            if rng is not None:
                msg += f" · alpha {rng[0]:g}..{rng[1]:g}°"
            if truncated:
                msg += f" · limited to first {MAX_PLOT_POLARS} selected polars"
            if active_polar is not None:
                msg += f" · highlighted thick: {polar_label(active_polar)}"
            self.status_label.setText(msg)

    # ------------------------------------------------- chart pop-out / highlight --
    def _on_legend_row_changed(self, row: int) -> None:
        if self._updating_legend or row < 0 or row >= len(self._selected_polars):
            return
        polar = self._selected_polars[row]
        if polar.id is not None:
            self._select_active_polar(polar.id)

    def _select_active_polar(self, polar_id: int | None) -> None:
        """Single entry point for the legend row, dropdown, table row and detached charts."""
        if polar_id is None:
            return
        idx = self.table_combo.findData(int(polar_id))
        if idx < 0:
            return
        if idx == self.table_combo.currentIndex():
            # Re-sync all three UIs (legend row, thick curve, table marking).
            self._plot_polars(self._selected_polars, self._plotted_truncated)
            self._apply_table_highlight()
            if not self._table_click_in_progress:
                self._select_first_table_row_for_active()
        else:
            self.table_combo.setCurrentIndex(idx)  # triggers _on_table_combo_changed

    def _detach_chart(self, kind: str) -> None:
        data = self._chart_data.get(kind)
        if data is None:
            return
        title, xlabel, ylabel, curves = data
        active_id = self.table_combo.currentData()
        win = self._detached_windows.get(kind)
        if win is None:
            win = DetachedPolarChart(
                None, title, xlabel, ylabel, curves, active_id, on_polar_clicked=self._select_active_polar
            )
            self._detached_windows[kind] = win
            win.finished.connect(lambda _result=0, k=kind: self._on_detached_closed(k))
            win.showMaximized()
            win.raise_()
            win.activateWindow()
        else:
            win.set_curves(curves, active_id)
            win.showMaximized()
            win.raise_()
            win.activateWindow()

    def _on_detached_closed(self, kind: str) -> None:
        self._detached_windows.pop(kind, None)

    def _sync_detached_windows(self) -> None:
        active_id = self.table_combo.currentData()
        for kind, win in list(self._detached_windows.items()):
            data = self._chart_data.get(kind)
            if data is None or not win.isVisible():
                continue
            win.set_curves(data[3], active_id)

    def closeEvent(self, event) -> None:  # noqa: N802
        for win in list(self._detached_windows.values()):
            try:
                win.close()
            except Exception:  # noqa: BLE001
                pass
        self._detached_windows.clear()
        super().closeEvent(event)

    def _update_table_combo(self, polars: list[Polar]) -> None:
        prev_id = self.table_combo.currentData()
        self._updating_combo = True
        self.table_combo.clear()
        for p in polars:
            self.table_combo.addItem(f"{polar_label(p)}  [{p.point_count} pts]", p.id)
        idx = self.table_combo.findData(prev_id)
        self.table_combo.setCurrentIndex(idx if idx >= 0 else (0 if polars else -1))
        self._updating_combo = False

    def _on_table_combo_changed(self, *_args) -> None:
        if self._updating_combo:
            return
        # Changing the selected polar updates the thick highlight, legend, detached
        # windows and the ➤/bold row marking in the data grid.
        self._plot_polars(self._selected_polars, self._plotted_truncated)
        self._apply_table_highlight()
        if not self._table_click_in_progress:
            self._select_first_table_row_for_active()

    def _table_polar_id_at(self, row: int) -> int | None:
        if row is None or int(row) < 0:
            return None
        lead = self.table.item(int(row), 0)
        if lead is None:
            return None
        pid = lead.data(Qt.ItemDataRole.UserRole)
        return int(pid) if pid is not None else None

    def _select_polar_from_table_row(self, row: int) -> None:
        """Make the polar shown in ``row`` the active (thick-line) polar."""
        if self._updating_table:
            return
        pid = self._table_polar_id_at(row)
        if pid is None:
            return
        if pid == self.table_combo.currentData():
            return
        self._table_click_in_progress = True
        try:
            self._select_active_polar(pid)
        finally:
            self._table_click_in_progress = False

    def _on_table_cell_clicked(self, row: int, column: int = 0) -> None:
        """Clicking any row in the lower-right data grid selects that row's polar."""
        self._select_polar_from_table_row(row)

    def _on_table_current_cell_changed(self, row: int, _col: int, _prev_row: int, _prev_col: int) -> None:
        """Keyboard / programmatic row changes in the data grid also select the polar."""
        self._select_polar_from_table_row(row)

    def _table_bold_font(self) -> QFont:
        font = QFont(self.table.font())
        font.setBold(True)
        return font

    def _apply_table_highlight(self) -> None:
        """Mark the rows of the selected polar (bold + ➤) without rebuilding the grid."""
        if self._updating_table or self.table.rowCount() == 0:
            return
        active_id = self.table_combo.currentData()
        bold = self._table_bold_font()
        normal = QFont(self.table.font())
        self._updating_table = True
        try:
            for r in range(self.table.rowCount()):
                lead = self.table.item(r, 0)
                if lead is None:
                    continue
                pid = lead.data(Qt.ItemDataRole.UserRole)
                is_active = pid is not None and int(pid) == active_id
                polar = self._polar_cache.get(int(pid)) if pid is not None else None
                airfoil_name = (polar.airfoil_name if polar is not None and polar.airfoil_name else "")
                lead.setText(("➤ " if is_active else "") + airfoil_name)
                for c in range(self.table.columnCount()):
                    cell = self.table.item(r, c)
                    if cell is not None:
                        cell.setFont(bold if is_active else normal)
        finally:
            self._updating_table = False

    def _select_first_table_row_for_active(self) -> None:
        if self._updating_table or self.table.rowCount() == 0:
            return
        active_id = self.table_combo.currentData()
        if active_id is None:
            return
        for r in range(self.table.rowCount()):
            lead = self.table.item(r, 0)
            if lead is not None and lead.data(Qt.ItemDataRole.UserRole) == active_id:
                self._updating_table = True
                try:
                    self.table.clearSelection()
                    self.table.selectRow(r)
                    self.table.scrollToItem(lead, QAbstractItemView.ScrollHint.PositionAtTop)
                finally:
                    self._updating_table = False
                return

    def _active_table_polar(self) -> Polar | None:
        pid = self.table_combo.currentData()
        if pid is None:
            if self._selected_polars:
                return self._selected_polars[0]
            return None
        if pid not in self._polar_cache:
            p = db.load_polar(self._conn, int(pid))
            if p is not None:
                self._polar_cache[int(pid)] = p
        return self._polar_cache.get(int(pid))

    def _update_table(self) -> None:
        """Populate the lower-right data grid with the points of ALL plotted polars."""
        active_id = self.table_combo.currentData()
        bold = self._table_bold_font()
        normal = QFont(self.table.font())
        rows_meta: list[tuple[Polar, object, str]] = []
        for i, polar in enumerate(self._selected_polars):
            color = POLAR_PALETTE[i % len(POLAR_PALETTE)]
            for p in self._filtered_points(polar):
                rows_meta.append((polar, p, color))
        self._updating_table = True
        try:
            self.table.setUpdatesEnabled(False)
            self.table.setRowCount(0)
            self.table.setRowCount(len(rows_meta))
            for r, (polar, p, color) in enumerate(rows_meta):
                is_active = polar.id == active_id
                values = [
                    ("➤ " if is_active else "") + (polar.airfoil_name or ""),
                    polar.name, f"{polar.reynolds:,.0f}", str(polar.polar_type), polar.source,
                    _fmt(p.alpha, 3), _fmt(p.cl, 4), _fmt(p.cd, 5), _fmt(p.cdp, 5), _fmt(p.cm, 4),
                    _fmt(p.top_xtr, 4), _fmt(p.bot_xtr, 4),
                ]
                for c, v in enumerate(values):
                    item = QTableWidgetItem(v)
                    if c in (5, 6, 7, 8, 9, 10, 11):
                        item.setTextAlignment(int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
                    if c == 1:
                        item.setForeground(QBrush(QColor(color)))
                    if polar.id is not None:
                        item.setData(Qt.ItemDataRole.UserRole, int(polar.id))
                    if is_active:
                        item.setFont(bold)
                    self.table.setItem(r, c, item)
        finally:
            self.table.setUpdatesEnabled(True)
            self._updating_table = False
        self._select_first_table_row_for_active()

    # ------------------------------------------------------------- exports --
    def export_pol(self, path: str | Path) -> Path | None:
        if not self._selected_polars:
            self.status_label.setText("Nothing to export — select at least one polar.")
            return None
        try:
            out = export_polars_pol(path, self._selected_polars)
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Export .POL failed: {exc}")
            return None
        self.status_label.setText(f"Exported {len(self._selected_polars)} polar(s) to {out}")
        return out

    def export_csv(self, path: str | Path) -> Path | None:
        if not self._selected_polars:
            self.status_label.setText("Nothing to export — select at least one polar.")
            return None
        try:
            out = export_polars_csv(path, self._selected_polars)
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Export .CSV failed: {exc}")
            return None
        self.status_label.setText(f"Exported {len(self._selected_polars)} polar(s) to {out}")
        return out

    def _export_dialog(self, kind: str) -> None:
        if not self._selected_polars:
            QMessageBox.information(self, "Export polars", "Select at least one polar in the tree first.")
            return
        base_name = _safe_filename(self._selected_polars[0].airfoil_name or self._selected_polars[0].name)
        if kind == "pol":
            default = exports_dir() / f"{base_name}_polars.pol"
            path, _ = QFileDialog.getSaveFileName(self, "Export .POL", str(default), "XFoil polar (*.pol)")
            if path:
                p = Path(path) if Path(path).suffix.lower() == ".pol" else Path(path).with_suffix(".pol")
                if self.export_pol(p) is None:
                    QMessageBox.warning(self, "Export .POL", self.status_label.text())
        else:
            default = exports_dir() / f"{base_name}_polars.csv"
            path, _ = QFileDialog.getSaveFileName(self, "Export .CSV", str(default), "CSV table (*.csv)")
            if path:
                p = Path(path) if Path(path).suffix.lower() == ".csv" else Path(path).with_suffix(".csv")
                if self.export_csv(p) is None:
                    QMessageBox.warning(self, "Export .CSV", self.status_label.text())

    # -------------------------------------------------------------- import --
    def _active_airfoil_id(self) -> int | None:
        item = self.tree.currentItem()
        if item is not None:
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if data:
                return int(data[1]) if data[0] == "airfoil" else int(data[2])
        if self._selected_polars and self._selected_polars[0].airfoil_id is not None:
            return int(self._selected_polars[0].airfoil_id)
        return self._initial_airfoil_id

    def import_pol_file(self, path: str | Path, airfoil_id: int | None = None) -> list[int]:
        """Import all polar blocks from a .pol file for the target airfoil; returns new ids."""
        target = airfoil_id if airfoil_id is not None else self._active_airfoil_id()
        if target is None or db.get_airfoil(self._conn, target) is None:
            raise ValueError("Select a target airfoil in the tree before importing a .pol file.")
        parsed = parse_pol_file(path)
        new_ids: list[int] = []
        for polar in parsed:
            if polar.reynolds and polar.reynolds > 0:
                re_val = float(polar.reynolds)
            else:
                re_val = 100000.0
            name = polar.name if len(parsed) == 1 else f"{polar.name} — Re {re_val:,.0f}"
            pid = db.save_polar(
                self._conn, target, name, polar.points, source="imported",
                polar_type=polar.polar_type, reynolds=re_val, mach=polar.mach, ncrit=polar.ncrit,
                note=f"Imported from {Path(path).name}", is_custom=True,
            )
            new_ids.append(pid)
        self._reload_airfoil(target, select_ids=new_ids)
        self.tree.setCurrentItem(self._airfoil_items[target])
        self.status_label.setText(f"Imported {len(new_ids)} polar block(s) from {Path(path).name} for “{self._summary_by_id[target].name}”.")
        return new_ids

    def _import_dialog(self) -> None:
        start = exports_dir()
        path, _ = QFileDialog.getOpenFileName(
            self, "Import XFoil polar (.pol)", str(start), "XFoil polar (*.pol *.txt);;All files (*)"
        )
        if not path:
            return
        try:
            self.import_pol_file(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Import .POL", str(exc))
            self.status_label.setText(f"Import failed: {exc}")

    # -------------------------------------------------------------- delete --
    def refresh_counts(self) -> None:
        counts: dict[int, int] = {}
        for r in self._conn.execute("SELECT airfoil_id, COUNT(*) FROM polars GROUP BY airfoil_id").fetchall():
            counts[int(r[0])] = int(r[1])
        self._polar_counts = counts

    def _reload_airfoil(self, airfoil_id: int, *, select_ids: list[int] | None = None) -> None:
        item = self._airfoil_items.get(airfoil_id)
        self.refresh_counts()
        if item is None:
            return
        # Remember which polars of this airfoil are currently checked so a reload
        # (e.g. after deleting ONE polar) keeps all the other curves selected/plotted.
        previously_checked = {
            pid
            for pid, s in self._polar_summaries.items()
            if s.airfoil_id == airfoil_id
            and pid in self._polar_items
            and self._polar_items[pid].checkState(0) == Qt.CheckState.Checked
        }
        # Remove stale cache entries for this airfoil and reload children.
        for pid, s in list(self._polar_summaries.items()):
            if s.airfoil_id == airfoil_id:
                self._polar_summaries.pop(pid, None)
                self._polar_items.pop(pid, None)
                self._polar_cache.pop(pid, None)
        self._children_loaded.discard(airfoil_id)
        # Update top-level checkable flag/text.
        n = self._polar_counts.get(airfoil_id, 0)
        self._updating_tree = True
        item.setText(0, f"{self._summary_by_id[airfoil_id].name}  [{n} polar{'s' if n != 1 else ''}]" if n else self._summary_by_id[airfoil_id].name)
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if n > 0:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
            if not (item.flags() & Qt.ItemFlag.ItemIsUserCheckable):
                item.setCheckState(0, Qt.CheckState.Unchecked)
        item.setFlags(flags)
        self._updating_tree = False
        if n > 0:
            self._ensure_children(item)
        else:
            self._updating_tree = True
            item.takeChildren()
            self._updating_tree = False
        # Re-check the still-existing previous selection plus any explicitly requested ids.
        final_checked = (previously_checked | set(select_ids or [])) & set(self._polar_items)
        self._updating_tree = True
        for pid in final_checked:
            child = self._polar_items.get(pid)
            if child is not None:
                child.setCheckState(0, Qt.CheckState.Checked)
        # Sync the airfoil parent check state (Checked / PartiallyChecked / Unchecked).
        states = [
            item.child(i).checkState(0)
            for i in range(item.childCount())
            if item.child(i).data(0, Qt.ItemDataRole.UserRole)
        ]
        checked = sum(1 for s in states if s == Qt.CheckState.Checked)
        if states and checked == len(states):
            item.setCheckState(0, Qt.CheckState.Checked)
        elif checked:
            item.setCheckState(0, Qt.CheckState.PartiallyChecked)
        else:
            item.setCheckState(0, Qt.CheckState.Unchecked)
        self._updating_tree = False
        self._refresh_selected()

    def delete_polars(self, ids: list[int]) -> int:
        affected: set[int] = set()
        deleted = 0
        for pid in ids:
            summary = self._polar_summaries.get(pid) or db.get_polar_summary(self._conn, pid)
            try:
                db.delete_polar(self._conn, pid)
            except Exception as exc:  # noqa: BLE001
                self.status_label.setText(str(exc))
                continue
            deleted += 1
            if summary is not None:
                affected.add(summary.airfoil_id)
        for aid in affected:
            self._reload_airfoil(aid)
        if deleted:
            self.status_label.setText(f"Deleted {deleted} polar(s).")
        return deleted

    def _delete_dialog(self) -> None:
        dlg = DeletePolarsDialog(self, self._conn)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            ids = dlg.selected_ids()
            if not ids:
                QMessageBox.information(
                    self, "Delete polars", "Click one or more rows in the list first (Ctrl/Shift-click for several)."
                )
                return
            names = []
            for pid in ids:
                s = db.get_polar_summary(self._conn, pid)
                if s is not None:
                    names.append(f"• {s.airfoil_name} — {s.name} (Re {s.reynolds:,.0f})")
            preview = "\n".join(names[:8]) + ("\n…" if len(names) > 8 else "")
            answer = QMessageBox.question(
                self,
                "Delete polar(s)",
                f"Delete {len(ids)} selected polar(s)? Other polars are kept.\n\n{preview}\n\nThis cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self.delete_polars(ids)

    # ----------------------------------------------------------- calculate --
    def _open_calculate_dialog(self) -> None:
        aid = self._active_airfoil_id()
        if aid is None:
            QMessageBox.information(self, "Calculate new polar", "Select an airfoil in the tree first.")
            return
        try:
            geom = normalized_from_selig(db.load_coordinates(self._conn, aid))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Calculate new polar", f"Could not load airfoil coordinates:\n{exc}")
            return
        dlg = CalculatePolarDialog(
            self, self._conn, aid, geom, xfoil_exe=self._xfoil_exe, settings_path=self._settings_path
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.saved_polar_ids:
            new_ids = list(dlg.saved_polar_ids)
            self.tree.setCurrentItem(self._airfoil_items[aid])
            self._reload_airfoil(aid, select_ids=new_ids)
            self.status_label.setText(
                f"XFoil calculation saved {len(new_ids)} polar(s) for “{self._summary_by_id[aid].name}”: "
                + ", ".join(f"#{pid}" for pid in new_ids)
            )


# --------------------------------------------------------------------------- #
# Pressure coefficient Cp dialog (XFoil CPWR)
# --------------------------------------------------------------------------- #
class CpDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None,
        conn,
        airfoil_id: int,
        geom,
        *,
        xfoil_exe: str | Path | None = None,
        settings: XfoilSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self._conn = conn
        self._airfoil_id = int(airfoil_id)
        self._geom = geom
        self._xfoil_exe = Path(xfoil_exe) if xfoil_exe else xfoil_exe_path()
        self._settings = settings or load_xfoil_settings(xfoil_settings_path())
        summary = db.get_airfoil(conn, self._airfoil_id)
        self._airfoil_name = summary.name if summary else f"Airfoil {self._airfoil_id}"
        self.result: XfoilCpResult | None = None
        self.setWindowTitle(f"Pressure coefficient Cp — {self._airfoil_name}")
        self.resize(1000, 720)
        root = QVBoxLayout(self)
        title = QLabel(f"Pressure coefficient Cp around the airfoil — {self._airfoil_name}", self)
        f = QFont(title.font())
        f.setBold(True)
        f.setPointSize(f.pointSize() + 2)
        title.setFont(f)
        root.addWidget(title)
        root.addWidget(_small_label(
            "Static Cp distribution computed with XFoil CPWR in a temporary directory. The table below lists the pressure values and the geometry can be inspected in the main window.",
            self,
        ))
        form = QHBoxLayout()
        self.alpha_spin = QDoubleSpinBox(self)
        self.alpha_spin.setRange(-20.0, 25.0)
        self.alpha_spin.setDecimals(2)
        self.alpha_spin.setSingleStep(0.5)
        self.alpha_spin.setValue(4.0)
        self.alpha_spin.setPrefix("alpha = ")
        self.alpha_spin.setSuffix(" °")
        self.re_spin = QDoubleSpinBox(self)
        self.re_spin.setRange(100.0, 1e8)
        self.re_spin.setDecimals(0)
        self.re_spin.setSingleStep(10000.0)
        self.re_spin.setValue(100000.0)
        self.re_spin.setPrefix("Re = ")
        self.mach_spin = QDoubleSpinBox(self)
        self.mach_spin.setRange(0.0, 0.99)
        self.mach_spin.setDecimals(4)
        self.mach_spin.setSingleStep(0.05)
        self.mach_spin.setValue(float(self._settings.mach))
        self.mach_spin.setPrefix("Mach = ")
        self.ncrit_spin = QDoubleSpinBox(self)
        self.ncrit_spin.setRange(0.0, 30.0)
        self.ncrit_spin.setDecimals(2)
        self.ncrit_spin.setSingleStep(0.5)
        self.ncrit_spin.setValue(float(self._settings.ncrit))
        self.ncrit_spin.setPrefix("Ncrit = ")
        for w in (self.alpha_spin, self.re_spin, self.mach_spin, self.ncrit_spin):
            form.addWidget(w)
        self.calc_btn = QPushButton("Draw Cp", self)
        self.calc_btn.clicked.connect(self._on_calculate)
        form.addWidget(self.calc_btn)
        form.addStretch(1)
        root.addLayout(form)

        self.plot = pg.PlotWidget(background="w")
        self.plot.setTitle("Cp vs x/c (negative Cp upward — suction peaks north)", color="#1f2933", size="10pt")
        self.plot.setLabel("bottom", "x / c")
        self.plot.setLabel("left", "Cp")
        self.plot.showGrid(x=True, y=True, alpha=0.22)
        self.plot.hideButtons()
        self.plot.getViewBox().invertY(True)
        root.addWidget(self.plot, 1)
        self.info_label = QLabel("", self)
        self.info_label.setStyleSheet("color: #1d4ed8;")
        self.info_label.setWordWrap(True)
        root.addWidget(self.info_label)
        if self._xfoil_exe is None or not self._xfoil_exe.exists():
            self.info_label.setStyleSheet("color: #b42318;")
            self.info_label.setText("Xfoil.exe was not found.")
            self.calc_btn.setEnabled(False)
        row = QHBoxLayout()
        row.addStretch(1)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        row.addWidget(close_btn)
        root.addLayout(row)

    def calculate(self) -> XfoilCpResult | None:
        if self._xfoil_exe is None or not self._xfoil_exe.exists():
            self.info_label.setText("Xfoil.exe was not found.")
            return None
        self.info_label.setStyleSheet("color: #1d4ed8;")
        self.info_label.setText("Running XFoil CPWR…")
        self.calc_btn.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            res = run_xfoil_cp(
                self._xfoil_exe, self._geom, alpha_deg=float(self.alpha_spin.value()),
                reynolds=float(self.re_spin.value()), mach=float(self.mach_spin.value()),
                ncrit=float(self.ncrit_spin.value()), iterations=int(max(self._settings.iterations, 10)),
                timeout_s=float(self._settings.timeout_s), airfoil_name=self._airfoil_name,
            )
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            self.calc_btn.setEnabled(True)
            self.info_label.setStyleSheet("color: #b42318;")
            self.info_label.setText(str(exc))
            QMessageBox.warning(self, "Cp calculation failed", str(exc))
            return None
        QApplication.restoreOverrideCursor()
        self.calc_btn.setEnabled(True)
        self.result = res
        self.plot.clear()
        d = res.distribution
        self.plot.plot([p[0] for p in d.upper], [p[1] for p in d.upper],
                       pen=pg.mkPen("#d92d20", width=2.0), name="Upper")
        self.plot.plot([p[0] for p in d.lower], [p[1] for p in d.lower],
                       pen=pg.mkPen("#1d4ed8", width=2.0), name="Lower")
        self.plot.autoRange()
        parts = [f"alpha {res.alpha_deg:g}°", f"Re {res.reynolds:,.0f}", f"Mach {res.mach:g}", f"Ncrit {res.ncrit:g}"]
        if res.cl is not None:
            parts.append(f"CL {res.cl:.4f}")
        if res.cd is not None:
            parts.append(f"CD {res.cd:.5f}")
        if res.cm is not None:
            parts.append(f"Cm {res.cm:.4f}")
        parts.append(f"{len(d.contour)} surface points")
        self.info_label.setText(" · ".join(parts))
        return res

    def _on_calculate(self) -> None:
        self.calculate()


# --------------------------------------------------------------------------- #
# XFoil settings dialog (matches the classic XFoil settings screen)
# --------------------------------------------------------------------------- #
class XFoilSettingsDialog(QDialog):
    NCRIT_ITEMS = [
        "9.00 -> average wind tunnel",
        "12.00 -> clean wind tunnel",
        "5.00 -> dirty wind tunnel",
    ]

    def __init__(self, parent: QWidget | None, settings_path: str | Path | None = None) -> None:
        super().__init__(parent)
        self._path = Path(settings_path) if settings_path else xfoil_settings_path()
        self.result_settings = load_xfoil_settings(self._path)
        self.setWindowTitle("XFoil settings :")
        self.setMinimumWidth(590)

        root = QVBoxLayout(self)
        self.hide_xfoil_chk = QCheckBox("Hide XFoil during processing", self)
        self.hide_output_chk = QCheckBox("Hide XFoil output during processing", self)
        root.addWidget(self.hide_xfoil_chk)
        root.addWidget(self.hide_output_chk)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        r = 0
        grid.addWidget(QLabel("Processing type:", self), r, 0)
        self.type_combo = QComboBox(self)
        self.type_combo.addItem("TYPE = 1 (raccomandato)", 1)
        self.type_combo.addItem("TYPE = 2", 2)
        self.type_combo.addItem("TYPE = 3", 3)
        grid.addWidget(self.type_combo, r, 1, 1, 2)
        grid.addWidget(_small_label("(default TYPE = 1)", self), r, 3)
        r += 1
        grid.addWidget(QLabel("Iterations number:", self), r, 0)
        self.iterations_spin = QSpinBox(self)
        self.iterations_spin.setRange(1, 2000)
        grid.addWidget(self.iterations_spin, r, 1)
        grid.addWidget(_small_label("(default 10)", self), r, 3)
        r += 1
        grid.addWidget(QLabel("Alpha angle step:", self), r, 0)
        self.alpha_step_spin = self._dspin(0.01, 5.0, 0.01, 2)
        grid.addWidget(self.alpha_step_spin, r, 1)
        grid.addWidget(_small_label("(default 0.1)", self), r, 3)
        r += 1
        grid.addWidget(QLabel("Max alpha range:", self), r, 0)
        self.max_alpha_spin = self._dspin(1.0, 90.0, 1.0, 2)
        grid.addWidget(self.max_alpha_spin, r, 1)
        grid.addWidget(_small_label("(default 36)", self), r, 3)
        r += 1
        self.filt_chk = QCheckBox("Smooth airfoil surface with a FILT value =", self)
        grid.addWidget(self.filt_chk, r, 0, 1, 2)
        self.filt_spin = self._dspin(0.0, 10.0, 0.1, 2)
        grid.addWidget(self.filt_spin, r, 2)
        grid.addWidget(_small_label("(default 1.0)", self), r, 3)
        r += 1
        grid.addWidget(QLabel("Ncrit :", self), r, 0)
        self.ncrit_combo = QComboBox(self)
        self.ncrit_combo.setEditable(True)
        self.ncrit_combo.addItems(self.NCRIT_ITEMS + ["7.00", "10.00", "11.00"])
        grid.addWidget(self.ncrit_combo, r, 1, 1, 2)
        grid.addWidget(_small_label("(default 9.00)", self), r, 3)
        r += 1
        grid.addWidget(QLabel("Mach num.", self), r, 0)
        self.mach_spin = self._dspin(0.0, 0.99, 0.05, 4)
        grid.addWidget(self.mach_spin, r, 1)
        grid.addWidget(QLabel("VACC :", self), r, 2)
        self.vacc_spin = self._dspin(0.0, 1.0, 0.005, 4)
        grid.addWidget(self.vacc_spin, r, 3)
        r += 1
        self.ppar_chk = QCheckBox("Apply PPAR - N =", self)
        grid.addWidget(self.ppar_chk, r, 0, 1, 2)
        self.ppar_spin = QSpinBox(self)
        self.ppar_spin.setRange(20, 400)
        grid.addWidget(self.ppar_spin, r, 2)
        grid.addWidget(_small_label("(default checked - 80)", self), r, 3)
        r += 1
        self.recompute_chk = QCheckBox("Re-compute data (default=unchecked!)", self)
        grid.addWidget(self.recompute_chk, r, 0, 1, 2)
        r += 1
        root.addLayout(grid)

        timeout_box = QGroupBox("How to avoid XFoil calculation from freezing :", self)
        tb = QGridLayout(timeout_box)
        tb.addWidget(QLabel("By assigning a max working time of", self), 0, 0)
        self.timeout_spin = self._dspin(1.0, 600.0, 5.0, 1)
        tb.addWidget(self.timeout_spin, 0, 1)
        tb.addWidget(QLabel("seconds", self), 0, 2)
        tb.addWidget(QLabel("Max Startup for XFoil =", self), 1, 0)
        self.startup_spin = self._dspin(1.0, 120.0, 1.0, 1)
        tb.addWidget(self.startup_spin, 1, 1)
        tb.addWidget(QLabel("s · Max for coordinate =", self), 1, 2)
        self.coord_spin = self._dspin(1.0, 120.0, 1.0, 1)
        tb.addWidget(self.coord_spin, 1, 3)
        tb.addWidget(QLabel("s", self), 1, 4)
        self.confirm_timeout_chk = QCheckBox("Request confirmation before stopping XFoil execution on timeout expiring", self)
        tb.addWidget(self.confirm_timeout_chk, 2, 0, 1, 5)
        root.addWidget(timeout_box)

        row = QHBoxLayout()
        self.reset_btn = QPushButton("Reset to default", self)
        self.reset_btn.clicked.connect(self._reset_defaults)
        row.addWidget(self.reset_btn)
        row.addStretch(1)
        ok_btn = QPushButton("OK", self)
        ok_btn.clicked.connect(self._on_ok)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        row.addWidget(ok_btn)
        row.addWidget(cancel_btn)
        root.addLayout(row)
        self._apply_to_controls(self.result_settings)

    @staticmethod
    def _dspin(minimum: float, maximum: float, step: float, decimals: int) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(minimum, maximum)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        return sp

    @staticmethod
    def _parse_ncrit_text(text: str, fallback: float) -> float:
        token = str(text).strip().split()[0] if str(text).strip() else ""
        try:
            return float(token)
        except ValueError:
            return fallback

    def _apply_to_controls(self, s: XfoilSettings) -> None:
        self.hide_xfoil_chk.setChecked(s.hide_xfoil)
        self.hide_output_chk.setChecked(s.hide_output)
        self.type_combo.setCurrentIndex(max(0, min(2, int(s.processing_type) - 1)))
        self.iterations_spin.setValue(int(s.iterations))
        self.alpha_step_spin.setValue(float(s.alpha_step))
        self.max_alpha_spin.setValue(float(s.max_alpha_range))
        self.filt_chk.setChecked(bool(s.filt_enabled))
        self.filt_spin.setValue(float(s.filt_value))
        matched = -1
        for i in range(self.ncrit_combo.count()):
            if abs(self._parse_ncrit_text(self.ncrit_combo.itemText(i), 9.0) - s.ncrit) < 0.01:
                matched = i
                break
        if matched >= 0:
            self.ncrit_combo.setCurrentIndex(matched)
        else:
            self.ncrit_combo.setCurrentText(f"{s.ncrit:.2f}")
        self.mach_spin.setValue(float(s.mach))
        self.vacc_spin.setValue(float(s.vacc))
        self.ppar_chk.setChecked(bool(s.ppar_enabled))
        self.ppar_spin.setValue(int(s.ppar_n))
        self.recompute_chk.setChecked(bool(s.recompute_data))
        self.timeout_spin.setValue(float(s.timeout_s))
        self.startup_spin.setValue(float(s.max_startup_s))
        self.coord_spin.setValue(float(s.max_coord_s))
        self.confirm_timeout_chk.setChecked(bool(s.confirm_on_timeout))

    def _reset_defaults(self) -> None:
        self._apply_to_controls(default_xfoil_settings())

    def settings_from_controls(self) -> XfoilSettings:
        ncrit = self._parse_ncrit_text(self.ncrit_combo.currentText(), 9.0)
        return xfoil_settings_from_dict({
            "hide_xfoil": self.hide_xfoil_chk.isChecked(),
            "hide_output": self.hide_output_chk.isChecked(),
            "processing_type": int(self.type_combo.currentData()),
            "iterations": int(self.iterations_spin.value()),
            "alpha_step": float(self.alpha_step_spin.value()),
            "max_alpha_range": float(self.max_alpha_spin.value()),
            "filt_enabled": self.filt_chk.isChecked(),
            "filt_value": float(self.filt_spin.value()),
            "ncrit": ncrit,
            "mach": float(self.mach_spin.value()),
            "vacc": float(self.vacc_spin.value()),
            "ppar_enabled": self.ppar_chk.isChecked(),
            "ppar_n": int(self.ppar_spin.value()),
            "recompute_data": self.recompute_chk.isChecked(),
            "timeout_s": float(self.timeout_spin.value()),
            "max_startup_s": float(self.startup_spin.value()),
            "max_coord_s": float(self.coord_spin.value()),
            "confirm_on_timeout": self.confirm_timeout_chk.isChecked(),
        })

    def _on_ok(self) -> None:
        try:
            s = self.settings_from_controls()
            save_xfoil_settings(self._path, s)
            self.result_settings = s
            self.accept()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "XFoil settings", str(exc))
