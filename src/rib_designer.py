"""Phase 3B Ribs-templates designer GUI (Qt) with live locked-aspect pyqtgraph preview.

Triggered from the Ribs-templates menu and the main window's bottom-right
"Begin printing..." button.  All CAD/geometry math lives in
:mod:`src.rib_geometry`; this module only collects input and previews/exports.
"""

from __future__ import annotations

import copy
import os
import tempfile
from pathlib import Path

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.geometry import NormalizedAirfoil  # noqa: E402
from src.resources import exports_dir  # noqa: E402
from src.rib_geometry import (  # noqa: E402
    BUILDING_TYPES,
    LE_SHAPES,
    SPAR_SHAPES,
    LighteningHole,
    PrimarySpar,
    RibLayout,
    RibSettings,
    Spar,
    build_rib_layout,
    default_extra_spars,
    default_lightening_holes,
    default_primary_spars,
    default_rib_settings,
    export_rib_dxf,
    export_rib_pdf,
    load_rib_preset,
    print_pdf_file,
    save_rib_preset,
    station_tick_segments,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INCH_MM = 25.4


# --------------------------------------------------------------------------- #
# Reusable live preview widget (mm coordinates, locked aspect ratio)
# --------------------------------------------------------------------------- #
class RibPreviewWidget(QWidget):
    """Equal-aspect pyqtgraph preview of a :class:`RibLayout` in true mm proportions."""

    def __init__(self, parent: QWidget | None = None, *, min_height: int = 260) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget(background="w")
        self.plot.setAspectLocked(True, ratio=1.0)
        self.plot.showGrid(x=True, y=True, alpha=0.18)
        self.plot.setLabel("bottom", "x (mm)")
        self.plot.setLabel("left", "y (mm)")
        self.plot.hideButtons()
        self.plot.setMenuEnabled(True)
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        layout.addWidget(self.plot)
        self.setMinimumHeight(min_height)
        self._info_item = None

    def clear(self) -> None:
        self._info_item = None
        self.plot.clear()

    def _add_poly(self, pts: np.ndarray, pen: str, width: float = 1.6, brush=None) -> None:
        arr = np.asarray(pts, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 2:
            return
        if not np.allclose(arr[0], arr[-1], atol=1e-9):
            arr = np.vstack([arr, arr[0]])
        item = pg.PlotDataItem(arr[:, 0], arr[:, 1], pen=pg.mkPen(pen, width=width), brush=brush)
        self.plot.addItem(item)

    def _add_circle(self, center: tuple[float, float], radius: float, pen: str, width: float = 1.5, brush=None) -> None:
        if radius <= 0:
            return
        theta = np.linspace(0.0, 2.0 * np.pi, 65)
        cx, cy = center
        item = pg.PlotDataItem(cx + radius * np.cos(theta), cy + radius * np.sin(theta),
                               pen=pg.mkPen(pen, width=width), brush=brush)
        self.plot.addItem(item)

    def set_layout(self, layout: RibLayout | None) -> None:
        self.clear()
        if layout is None:
            return
        pw = self.plot

        # Skin bands + inner skin cut line.
        if layout.draw_skin and layout.inner_upper is not None and layout.inner_lower is not None:
            self._add_poly(np.vstack([layout.outer_upper, layout.inner_upper[::-1]]),
                           "#93c5fd", 0.6, pg.mkBrush(37, 99, 235, 35))
            self._add_poly(np.vstack([layout.outer_lower, layout.inner_lower[::-1]]),
                           "#93c5fd", 0.6, pg.mkBrush(37, 99, 235, 35))
        if layout.draw_skin and layout.inner_closed is not None:
            self._add_poly(layout.inner_closed, "#d92d20", 1.8)       # RIB_SKIN_CUT (trimmed)
        if layout.draw_outer:
            if layout.outer_trimmed is not None:
                # Template on: outer line trimmed at LE/TE where it meets the template.
                self._add_poly(layout.outer_trimmed, "#111827", 2.0)   # AIRFOIL_OUTER (trimmed)
            else:
                self._add_poly(layout.outer_closed, "#111827", 2.0)    # AIRFOIL_OUTER

        for poly in layout.le_shapes + layout.te_shapes:
            self._add_poly(poly, "#6b7280", 1.3, pg.mkBrush(107, 114, 128, 80))

        for sg in layout.spars:
            if sg.shape == "Circular" and sg.radius_mm is not None:
                self._add_circle(sg.center_mm, sg.radius_mm, "#b45309", 1.5, pg.mkBrush(245, 158, 11, 110))
            elif sg.polygon is not None:
                self._add_poly(sg.polygon, "#b45309", 1.5, pg.mkBrush(245, 158, 11, 110))

        for hg in layout.holes:
            self._add_circle(hg.center_mm, hg.radius_mm, "#0891b2", 1.5, pg.mkBrush(103, 232, 249, 120))

        for poly in layout.tab_polygons:
            self._add_poly(poly, "#7c3aed", 1.5, pg.mkBrush(167, 139, 250, 100))
        if layout.tab_baseline is not None:
            (x0, y0), (x1, y1) = layout.tab_baseline
            pw.plot([x0, x1], [y0, y1], pen=pg.mkPen("#7c3aed", width=1.1, style=Qt.PenStyle.DashLine))

        if layout.template is not None:
            self._add_poly(layout.template.polygon, "#0891b2", 1.8, pg.mkBrush(103, 232, 249, 80))
            for sl in layout.station_lines:
                up_tick, lo_tick = station_tick_segments(sl)
                # Short station ticks trimmed at the surfaces (no full chord lines).
                pw.plot([up_tick[0][0], up_tick[1][0]], [up_tick[0][1], up_tick[1][1]],
                        pen=pg.mkPen("#0e7490", width=1.1))
                pw.plot([lo_tick[0][0], lo_tick[1][0]], [lo_tick[0][1], lo_tick[1][1]],
                        pen=pg.mkPen("#0e7490", width=1.1))
                for (px, py), anchor, dy in (
                    (up_tick[1], (0.5, 1.0), 1.2),
                    (lo_tick[1], (0.5, 0.0), -1.2),
                ):
                    item = pg.TextItem(str(sl.index), color="#0e7490", anchor=anchor)
                    try:
                        item.textItem.setFont(QFont("Segoe UI", 7))
                    except Exception:  # noqa: BLE001
                        pass
                    item.setPos(px, py + dy)
                    item.setZValue(15)
                    pw.addItem(item)

        if layout.draw_chord_line:
            (x0, y0), (x1, y1) = layout.chord_line
            pw.plot([x0, x1], [y0, y1], pen=pg.mkPen("#98a2b3", width=1.0, style=Qt.PenStyle.DashLine))

        minx, miny, maxx, maxy = layout.bbox
        w = max(maxx - minx, 10.0)
        h = max(maxy - miny, 5.0)
        padx = max(0.06 * w, 5.0)
        pady = max(0.10 * h, 5.0)
        pw.setRange(xRange=(minx - padx, maxx + padx), yRange=(miny - pady, maxy + pady), padding=0.0)

        if layout.show_info and layout.info_lines:
            vr = pw.getViewBox().viewRange()
            x_span = vr[0][1] - vr[0][0]
            y_span = vr[1][1] - vr[1][0]
            item = pg.TextItem("\n".join(layout.info_lines), color="#111827", anchor=(0.0, 0.0),
                               fill=pg.mkBrush(255, 255, 255, 215))
            try:
                item.textItem.setFont(QFont("Segoe UI", 7))
            except Exception:  # noqa: BLE001
                pass
            item.setPos(vr[0][0] + 0.015 * x_span, vr[1][1] - 0.02 * y_span)
            item.setZValue(30)
            pw.addItem(item)
            self._info_item = item


# --------------------------------------------------------------------------- #
# Sub-dialog base
# --------------------------------------------------------------------------- #
class _RibSubDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None,
        geom: NormalizedAirfoil,
        settings: RibSettings,
        *,
        title: str,
        live_callback=None,
        resize: tuple[int, int] = (900, 780),
        preview_min_height: int = 230,
    ) -> None:
        super().__init__(parent)
        self._geom = geom
        self.settings = copy.deepcopy(settings)
        self._live_callback = live_callback
        self._loading = True
        self.setWindowTitle(title)
        self.resize(*resize)
        root = QVBoxLayout(self)
        self._root_layout = root
        self._build_controls(root)
        self._loading = False
        self.preview = RibPreviewWidget(self, min_height=preview_min_height)
        root.addWidget(self.preview, 1)
        self.error_label = QLabel("", self)
        self.error_label.setStyleSheet("color: #b42318;")
        self.error_label.setWordWrap(True)
        root.addWidget(self.error_label)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        ok_btn = QPushButton("OK", self)
        cancel_btn = QPushButton("Cancel", self)
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(ok_btn)
        btn_row.addWidget(cancel_btn)
        root.addLayout(btn_row)
        self._emit_live()

    # -- subclass hooks ------------------------------------------------------
    def _build_controls(self, root: QVBoxLayout) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _collect(self) -> None:  # pragma: no cover - abstract
        pass

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _spin(value: float, minimum: float, maximum: float, *, decimals: int = 2,
              step: float = 0.5, suffix: str = " mm") -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setSuffix(suffix)
        spin.setValue(float(value))
        return spin

    def _changed(self, *_args) -> None:
        if self._loading:
            return
        try:
            self._collect()
        except Exception as exc:  # noqa: BLE001
            self.error_label.setText(str(exc))
            return
        self._emit_live()

    def _emit_live(self) -> None:
        try:
            layout = build_rib_layout(self._geom, self.settings)
        except Exception as exc:  # noqa: BLE001
            self.preview.clear()
            self.error_label.setText(str(exc))
            return
        self.error_label.setText("")
        self.preview.set_layout(layout)
        if self._live_callback is not None:
            self._live_callback(copy.deepcopy(self.settings))

    def result_settings(self) -> RibSettings:
        return copy.deepcopy(self.settings)


# --------------------------------------------------------------------------- #
# Management > Rib components (leading edge, trailing edge, spars)
# --------------------------------------------------------------------------- #
class RibComponentsDialog(_RibSubDialog):
    def __init__(self, parent, geom, settings, live_callback=None) -> None:
        super().__init__(
            parent, geom, settings, title="Rib drawing settings: leading edge, trailing edge, spars",
            live_callback=live_callback, resize=(980, 860), preview_min_height=240,
        )

    def _build_controls(self, root: QVBoxLayout) -> None:
        comp = self.settings.components
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        # --- leading edge row ---
        self.le_chk = QCheckBox("Draw leading edge:", self)
        self.le_chk.setChecked(comp.draw_leading_edge)
        self.wle_spin = self._spin(comp.wle_mm, 0.0, 500.0, step=1.0, suffix=" mm")
        self.hle_spin = self._spin(comp.hle_mm, 0.0, 500.0, step=1.0, suffix=" mm")
        self.le_shape_combo = QComboBox(self)
        self.le_shape_combo.addItems(list(LE_SHAPES))
        self.le_shape_combo.setCurrentText(comp.le_shape if comp.le_shape in LE_SHAPES else LE_SHAPES[0])
        grid.addWidget(self.le_chk, 0, 0)
        grid.addWidget(QLabel("wle =", self), 0, 1)
        grid.addWidget(self.wle_spin, 0, 2)
        grid.addWidget(QLabel("mm   hle =", self), 0, 3)
        grid.addWidget(self.hle_spin, 0, 4)
        grid.addWidget(QLabel("mm", self), 0, 5)
        grid.addWidget(self.le_shape_combo, 0, 6, 1, 2)

        # --- trailing edge row ---
        self.te_chk = QCheckBox("Draw trailing edge:", self)
        self.te_chk.setChecked(comp.draw_trailing_edge)
        self.wte_spin = self._spin(comp.wte_mm, 0.0, 500.0, step=1.0, suffix=" mm")
        grid.addWidget(self.te_chk, 1, 0)
        grid.addWidget(QLabel("wte =", self), 1, 1)
        grid.addWidget(self.wte_spin, 1, 2)
        grid.addWidget(QLabel("mm", self), 1, 3)

        # --- eight primary spar rows ---
        self.ps_draw: list[QCheckBox] = []
        self.ps_x: list[QDoubleSpinBox | None] = []
        self.ps_w: list[QDoubleSpinBox] = []
        self.ps_h: list[QDoubleSpinBox] = []
        self.ps_align: list[QCheckBox] = []
        row = 3
        for i, ps in enumerate(list(comp.primary_spars)[:8]):
            chk = QCheckBox(ps.label or f"Primary spar {i + 1}", self)
            chk.setChecked(bool(ps.draw))
            grid.addWidget(chk, row, 0)
            col = 1
            x_spin = None
            if ps.station == "fixed":
                x_spin = self._spin(ps.x_pct, 0.0, 100.0, step=0.5, suffix=" %")
                grid.addWidget(x_spin, row, col)
                grid.addWidget(QLabel("% of the chord:", self), row, col + 1)
                col += 2
            else:
                desc = {"max_thickness": "(rib max thickness)",
                        "highest": "(highest point)",
                        "lowest": "(lowest point)"}.get(ps.station, "")
                grid.addWidget(QLabel(desc, self), row, col)
                col += 1
            w_label = "wus =" if ps.side == "upper" else "wls ="
            h_label = "hus =" if ps.side == "upper" else "hls ="
            w_spin = self._spin(ps.width_mm, 0.0, 100.0, step=0.5, suffix=" mm")
            h_spin = self._spin(ps.height_mm, 0.0, 100.0, step=0.5, suffix=" mm")
            grid.addWidget(QLabel(w_label, self), row, col)
            grid.addWidget(w_spin, row, col + 1)
            grid.addWidget(QLabel("mm   " + h_label, self), row, col + 2)
            grid.addWidget(h_spin, row, col + 3)
            grid.addWidget(QLabel("mm", self), row, col + 4)
            align = QCheckBox("(*)", self)
            align.setChecked(bool(ps.align))
            align.setToolTip("If enabled, the spar rectangle is rotated to match the local airfoil surface tangent.")
            grid.addWidget(align, row, col + 5)
            self.ps_draw.append(chk)
            self.ps_x.append(x_spin)
            self.ps_w.append(w_spin)
            self.ps_h.append(h_spin)
            self.ps_align.append(align)
            row += 1

        grid.setColumnStretch(8, 1)
        root.addLayout(grid)

        foot = QHBoxLayout()
        note = QLabel("(*) If enabled it forces the spar to be aligned with the airfoil surface", self)
        note.setStyleSheet("color: #667085;")
        foot.addWidget(note, 1)
        self.more_btn = QPushButton("More spars.....", self)
        self.more_btn.clicked.connect(self._open_more_spars)
        foot.addWidget(self.more_btn)
        root.addLayout(foot)

        for w in (self.le_chk, self.te_chk, *self.ps_draw, *self.ps_align):
            w.toggled.connect(self._changed)
        for w in (self.wle_spin, self.hle_spin, self.wte_spin, *[x for x in self.ps_x if x is not None], *self.ps_w, *self.ps_h):
            w.valueChanged.connect(self._changed)
        self.le_shape_combo.currentIndexChanged.connect(self._changed)

    def _collect(self) -> None:
        comp = self.settings.components
        comp.draw_leading_edge = self.le_chk.isChecked()
        comp.wle_mm = float(self.wle_spin.value())
        comp.hle_mm = float(self.hle_spin.value())
        comp.le_shape = self.le_shape_combo.currentText()
        comp.draw_trailing_edge = self.te_chk.isChecked()
        comp.wte_mm = float(self.wte_spin.value())
        for i, ps in enumerate(list(comp.primary_spars)[:8]):
            ps.draw = self.ps_draw[i].isChecked()
            if self.ps_x[i] is not None:
                ps.x_pct = float(self.ps_x[i].value())
            ps.width_mm = float(self.ps_w[i].value())
            ps.height_mm = float(self.ps_h[i].value())
            ps.align = self.ps_align[i].isChecked()

    def _on_more_live(self, new_settings: RibSettings) -> None:
        self.settings = copy.deepcopy(new_settings)
        self._emit_live()

    def _open_more_spars(self) -> None:
        original = copy.deepcopy(self.settings)
        dlg = MoreSparsDialog(self, self._geom, copy.deepcopy(self.settings), live_callback=self._on_more_live)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.settings.components.extra_spars = copy.deepcopy(dlg.result_settings().components.extra_spars)
        else:
            self.settings = original
        self._emit_live()


# --------------------------------------------------------------------------- #
# More spars dialog (20-row interactive table)
# --------------------------------------------------------------------------- #
class MoreSparsDialog(_RibSubDialog):
    COLS = ["Draw", "X pos. %", "Y pos. %", "Width (W) mm", "Height (H) mm", "Shape", "Align to the contour"]

    def __init__(self, parent, geom, settings, live_callback=None) -> None:
        super().__init__(
            parent, geom, settings, title="More spars.....",
            live_callback=live_callback, resize=(920, 800), preview_min_height=220,
        )

    def _make_float_item(self, value: float, tooltip: str = "") -> QTableWidgetItem:
        item = QTableWidgetItem(f"{value:.2f}")
        item.setTextAlignment(int(Qt.AlignmentFlag.AlignCenter))
        if tooltip:
            item.setToolTip(tooltip)
        return item

    def _build_controls(self, root: QVBoxLayout) -> None:
        spars = list(self.settings.components.extra_spars)[:20]
        while len(spars) < 20:
            spars.append(Spar())
        self.table = QTableWidget(20, len(self.COLS), self)
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setDefaultSectionSize(22)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self._shape_combos: list[QComboBox] = []
        self._load_table(spars)
        self.table.itemChanged.connect(self._on_table_changed)
        root.addWidget(self.table, 1)

        bottom = QGridLayout()
        self.batch_width = self._spin(8.0, 0.0, 100.0, step=0.5, suffix=" mm")
        self.batch_height = self._spin(8.0, 0.0, 100.0, step=0.5, suffix=" mm")
        self.batch_shape = QComboBox(self)
        self.batch_shape.addItems(list(SPAR_SHAPES))
        btn_w = QPushButton("<- apply to all", self)
        btn_h = QPushButton("<- apply to all", self)
        btn_s = QPushButton("<- apply to all", self)
        btn_w.clicked.connect(lambda: self._apply_all("width", float(self.batch_width.value())))
        btn_h.clicked.connect(lambda: self._apply_all("height", float(self.batch_height.value())))
        btn_s.clicked.connect(lambda: self._apply_all("shape", self.batch_shape.currentText()))
        bottom.addWidget(QLabel("Width (W):", self), 0, 0)
        bottom.addWidget(self.batch_width, 0, 1)
        bottom.addWidget(btn_w, 0, 2)
        bottom.addWidget(QLabel("Height (H):", self), 1, 0)
        bottom.addWidget(self.batch_height, 1, 1)
        bottom.addWidget(btn_h, 1, 2)
        bottom.addWidget(QLabel("Shape:", self), 2, 0)
        bottom.addWidget(self.batch_shape, 2, 1)
        bottom.addWidget(btn_s, 2, 2)
        self.btn_toggle_draw = QPushButton("Toggle 'Draw' for all spars", self)
        self.btn_toggle_align = QPushButton("Toggle 'Align to airfoil contour' for all spars", self)
        self.btn_toggle_draw.clicked.connect(lambda: self._toggle_all("draw"))
        self.btn_toggle_align.clicked.connect(lambda: self._toggle_all("align"))
        bottom.addWidget(self.btn_toggle_draw, 0, 3, 1, 2)
        bottom.addWidget(self.btn_toggle_align, 1, 3, 1, 2)
        bottom.setColumnStretch(3, 1)
        root.addLayout(bottom)

    def _load_table(self, spars: list[Spar]) -> None:
        self._loading = True
        for r, sp in enumerate(spars):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            chk.setCheckState(Qt.CheckState.Checked if sp.draw else Qt.CheckState.Unchecked)
            self.table.setItem(r, 0, chk)
            self.table.setItem(r, 1, self._make_float_item(sp.x_pct, "X position in % of chord"))
            self.table.setItem(r, 2, self._make_float_item(sp.y_pct, "100 % = upper skin, 0 % = lower skin"))
            self.table.setItem(r, 3, self._make_float_item(sp.width_mm, "Width W in mm"))
            self.table.setItem(r, 4, self._make_float_item(sp.height_mm, "Height H in mm"))
            combo = QComboBox(self.table)
            combo.addItems(list(SPAR_SHAPES))
            combo.setCurrentText(sp.shape if sp.shape in SPAR_SHAPES else SPAR_SHAPES[0])
            combo.currentIndexChanged.connect(self._changed)
            self.table.setCellWidget(r, 5, combo)
            self._shape_combos.append(combo)
            al = QTableWidgetItem()
            al.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            al.setCheckState(Qt.CheckState.Checked if sp.align else Qt.CheckState.Unchecked)
            al.setToolTip("Rotate the spar to match the local airfoil surface tangent angle")
            self.table.setItem(r, 6, al)
        self._loading = False

    @staticmethod
    def _float_from_item(item: QTableWidgetItem, fallback: float) -> float:
        try:
            text = item.text().replace("%", "").replace("mm", "").strip()
            v = float(text)
            return v if np.isfinite(v) else float(fallback)
        except (ValueError, AttributeError):
            return float(fallback)

    def _read_rows(self) -> list[Spar]:
        prev = list(self.settings.components.extra_spars)[:20]
        while len(prev) < 20:
            prev.append(Spar())
        out: list[Spar] = []
        for r in range(20):
            base = prev[r]
            draw_item = self.table.item(r, 0)
            align_item = self.table.item(r, 6)
            combo = self._shape_combos[r]
            out.append(
                Spar(
                    draw=bool(draw_item and draw_item.checkState() == Qt.CheckState.Checked),
                    x_pct=float(np.clip(self._float_from_item(self.table.item(r, 1), base.x_pct), 0.0, 100.0)),
                    y_pct=float(np.clip(self._float_from_item(self.table.item(r, 2), base.y_pct), 0.0, 100.0)),
                    width_mm=max(self._float_from_item(self.table.item(r, 3), base.width_mm), 0.0),
                    height_mm=max(self._float_from_item(self.table.item(r, 4), base.height_mm), 0.0),
                    shape=combo.currentText(),
                    align=bool(align_item and align_item.checkState() == Qt.CheckState.Checked),
                )
            )
        return out

    def _on_table_changed(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        # Normalise numeric cells after edits so invalid text snaps back.
        base = list(self.settings.components.extra_spars)[:20]
        while len(base) < 20:
            base.append(Spar())
        r, c = item.row(), item.column()
        if c in (1, 2, 3, 4):
            field = {1: "x_pct", 2: "y_pct", 3: "width_mm", 4: "height_mm"}[c]
            fallback = getattr(base[r], field) if r < len(base) else 0.0
            val = self._float_from_item(item, float(fallback))
            if c in (1, 2):
                val = float(np.clip(val, 0.0, 100.0))
            else:
                val = max(val, 0.0)
            self._loading = True
            item.setText(f"{val:.2f}")
            self._loading = False
        self._changed()

    def _collect(self) -> None:
        self.settings.components.extra_spars = self._read_rows()

    def _apply_all(self, field: str, value) -> None:
        self._loading = True
        for r in range(20):
            if field == "width":
                self.table.item(r, 3).setText(f"{float(value):.2f}")
            elif field == "height":
                self.table.item(r, 4).setText(f"{float(value):.2f}")
            elif field == "shape":
                self._shape_combos[r].setCurrentText(str(value))
        self._loading = False
        self._changed()

    def _toggle_all(self, field: str) -> None:
        col = 0 if field == "draw" else 6
        states = [self.table.item(r, col).checkState() == Qt.CheckState.Checked for r in range(20)]
        new_state = Qt.CheckState.Unchecked if all(states) else Qt.CheckState.Checked
        self._loading = True
        for r in range(20):
            self.table.item(r, col).setCheckState(new_state)
        self._loading = False
        self._changed()


# --------------------------------------------------------------------------- #
# Rib lightening holes dialog
# --------------------------------------------------------------------------- #
class LighteningDialog(_RibSubDialog):
    def __init__(self, parent, geom, settings, live_callback=None) -> None:
        super().__init__(
            parent, geom, settings, title="Rib lightening hole",
            live_callback=live_callback, resize=(780, 760), preview_min_height=240,
        )

    def _build_controls(self, root: QVBoxLayout) -> None:
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        holes = list(self.settings.lightening_holes)[:7]
        while len(holes) < 7:
            holes.append(LighteningHole())
        self.hole_chks: list[QCheckBox] = []
        self.hole_d: list[QDoubleSpinBox] = []
        self.hole_x: list[QDoubleSpinBox] = []
        self.hole_y: list[QDoubleSpinBox] = []
        for i, h in enumerate(holes):
            chk = QCheckBox("Circle with", self)
            chk.setChecked(bool(h.draw))
            d_spin = self._spin(h.diameter_pct, 0.0, 100.0, step=1.0, suffix=" %")
            x_spin = self._spin(h.x_pct, 0.0, 100.0, step=1.0, suffix=" %")
            y_spin = self._spin(h.y_pct, 0.0, 100.0, step=1.0, suffix=" %")
            grid.addWidget(chk, i, 0)
            grid.addWidget(d_spin, i, 1)
            grid.addWidget(QLabel("% rib thickness diameter, X =", self), i, 2)
            grid.addWidget(x_spin, i, 3)
            grid.addWidget(QLabel("% of the chord, Y =", self), i, 4)
            grid.addWidget(y_spin, i, 5)
            grid.addWidget(QLabel("% of rib thickness", self), i, 6)
            self.hole_chks.append(chk)
            self.hole_d.append(d_spin)
            self.hole_x.append(x_spin)
            self.hole_y.append(y_spin)
            for w in (chk,):
                w.toggled.connect(self._changed)
            for w in (d_spin, x_spin, y_spin):
                w.valueChanged.connect(self._changed)
        root.addLayout(grid)
        row = QHBoxLayout()
        self.default_btn = QPushButton("Set default values", self)
        self.default_btn.clicked.connect(self._set_defaults)
        row.addWidget(self.default_btn)
        row.addStretch(1)
        root.addLayout(row)

    def _set_defaults(self) -> None:
        defaults = default_lightening_holes()
        self._loading = True
        for i, h in enumerate(defaults):
            self.hole_chks[i].setChecked(True)
            self.hole_d[i].setValue(h.diameter_pct)
            self.hole_x[i].setValue(h.x_pct)
            self.hole_y[i].setValue(h.y_pct)
        self._loading = False
        self._changed()

    def _collect(self) -> None:
        self.settings.lightening_holes = [
            LighteningHole(
                draw=self.hole_chks[i].isChecked(),
                diameter_pct=float(self.hole_d[i].value()),
                x_pct=float(self.hole_x[i].value()),
                y_pct=float(self.hole_y[i].value()),
            )
            for i in range(7)
        ]


# --------------------------------------------------------------------------- #
# Building tabs dialog
# --------------------------------------------------------------------------- #
class BuildingTabsDialog(_RibSubDialog):
    def __init__(self, parent, geom, settings, live_callback=None) -> None:
        super().__init__(
            parent, geom, settings, title="Building tabs",
            live_callback=live_callback, resize=(860, 780), preview_min_height=250,
        )

    def _build_controls(self, root: QVBoxLayout) -> None:
        t = self.settings.building_tabs
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        self.draw_chk = QCheckBox("Draw building tabs", self)
        self.draw_chk.setChecked(bool(t.draw))
        grid.addWidget(self.draw_chk, 0, 0, 1, 2)

        grid.addWidget(QLabel("Building type:", self), 1, 0)
        self.type_combo = QComboBox(self)
        self.type_combo.addItems(list(BUILDING_TYPES))
        self.type_combo.setCurrentText(t.building_type if t.building_type in BUILDING_TYPES else BUILDING_TYPES[0])
        grid.addWidget(self.type_combo, 1, 1, 1, 5)

        self.wl_spin = self._spin(t.wl_pct, 0.0, 100.0, step=0.5, suffix=" %")
        self.dl_spin = self._spin(t.dl_pct, 0.0, 100.0, step=0.5, suffix=" %")
        self.h_spin = self._spin(t.h_mm, 0.0, 2000.0, step=0.5, suffix=" mm")
        self.wt_spin = self._spin(t.wt_pct, 0.0, 100.0, step=0.5, suffix=" %")
        self.dt_spin = self._spin(t.dt_pct, 0.0, 100.0, step=0.5, suffix=" %")
        self.inc_spin = self._spin(t.incidence_deg, -45.0, 45.0, step=0.1, suffix=" degrees")

        grid.addWidget(QLabel("Leading edge tab:", self), 2, 0)
        grid.addWidget(QLabel("wl =", self), 2, 1)
        grid.addWidget(self.wl_spin, 2, 2)
        grid.addWidget(QLabel("dl =", self), 2, 3)
        grid.addWidget(self.dl_spin, 2, 4)
        grid.addWidget(QLabel("h =", self), 2, 5)
        grid.addWidget(self.h_spin, 2, 6)
        grid.addWidget(QLabel("Trailing edge tab:", self), 3, 0)
        grid.addWidget(QLabel("wt =", self), 3, 1)
        grid.addWidget(self.wt_spin, 3, 2)
        grid.addWidget(QLabel("dt =", self), 3, 3)
        grid.addWidget(self.dt_spin, 3, 4)
        grid.addWidget(QLabel("Angle of incidence:", self), 4, 0)
        grid.addWidget(self.inc_spin, 4, 1)
        grid.addWidget(QLabel("degrees", self), 4, 2)
        grid.setColumnStretch(7, 1)
        root.addLayout(grid)
        hint = QLabel("Positive incidence rotates the airfoil nose-up about the leading edge relative to the horizontal building board baseline.", self)
        hint.setStyleSheet("color: #667085;")
        hint.setWordWrap(True)
        root.addWidget(hint)

        for w in (self.draw_chk,):
            w.toggled.connect(self._changed)
        for w in (self.wl_spin, self.dl_spin, self.h_spin, self.wt_spin, self.dt_spin, self.inc_spin):
            w.valueChanged.connect(self._changed)
        self.type_combo.currentIndexChanged.connect(self._changed)

    def _collect(self) -> None:
        t = self.settings.building_tabs
        t.draw = self.draw_chk.isChecked()
        t.building_type = self.type_combo.currentText()
        t.wl_pct = float(self.wl_spin.value())
        t.dl_pct = float(self.dl_spin.value())
        t.wt_pct = float(self.wt_spin.value())
        t.dt_pct = float(self.dt_spin.value())
        t.h_mm = float(self.h_spin.value())
        t.incidence_deg = float(self.inc_spin.value())
        full = t.building_type == "Full bottom jig"
        for w in (self.wl_spin, self.dl_spin, self.wt_spin, self.dt_spin):
            w.setEnabled(not full)


# --------------------------------------------------------------------------- #
# Foam-cutting template dialog
# --------------------------------------------------------------------------- #
class TemplateSettingsDialog(_RibSubDialog):
    def __init__(self, parent, geom, settings, live_callback=None) -> None:
        super().__init__(
            parent, geom, settings, title="Template settings:",
            live_callback=live_callback, resize=(820, 760), preview_min_height=260,
        )

    def _build_controls(self, root: QVBoxLayout) -> None:
        t = self.settings.template
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        self.draw_chk = QCheckBox("Draw template:", self)
        self.draw_chk.setChecked(bool(t.draw))
        grid.addWidget(self.draw_chk, 0, 0, 1, 2)
        self.w1_spin = self._spin(t.w1_mm, 0.0, 2000.0, step=1.0, suffix=" mm")
        self.w2_spin = self._spin(t.w2_mm, 0.0, 2000.0, step=1.0, suffix=" mm")
        self.h_spin = self._spin(t.h_mm, 0.0, 3000.0, step=1.0, suffix=" mm")
        self.alpha_spin = self._spin(t.alpha_deg, -45.0, 45.0, step=0.5, suffix=" degrees")
        self.station_spin = QSpinBox(self)
        self.station_spin.setRange(0, 60)
        self.station_spin.setValue(int(t.station_lines))
        grid.addWidget(QLabel("w1 =", self), 1, 0)
        grid.addWidget(self.w1_spin, 1, 1)
        grid.addWidget(QLabel("w2 =", self), 1, 2)
        grid.addWidget(self.w2_spin, 1, 3)
        grid.addWidget(QLabel("h =", self), 2, 0)
        grid.addWidget(self.h_spin, 2, 1)
        grid.addWidget(QLabel("alpha", self), 2, 2)
        grid.addWidget(self.alpha_spin, 2, 3)
        grid.addWidget(QLabel("Station lines number:", self), 3, 0)
        grid.addWidget(self.station_spin, 3, 1)
        grid.setColumnStretch(4, 1)
        root.addLayout(grid)
        hint = QLabel("Station ticks 0..N are marked on the upper and lower surfaces for synchronized two-person hot-wire foam cutting.", self)
        hint.setStyleSheet("color: #667085;")
        hint.setWordWrap(True)
        root.addWidget(hint)
        self.draw_chk.toggled.connect(self._changed)
        for w in (self.w1_spin, self.w2_spin, self.h_spin, self.alpha_spin):
            w.valueChanged.connect(self._changed)
        self.station_spin.valueChanged.connect(self._changed)

    def _collect(self) -> None:
        t = self.settings.template
        t.draw = self.draw_chk.isChecked()
        t.w1_mm = float(self.w1_spin.value())
        t.w2_mm = float(self.w2_spin.value())
        t.h_mm = float(self.h_spin.value())
        t.alpha_deg = float(self.alpha_spin.value())
        t.station_lines = int(self.station_spin.value())


# --------------------------------------------------------------------------- #
# Main "Begin printing" workspace dialog
# --------------------------------------------------------------------------- #
class RibDesignerDialog(QDialog):
    """Main Ribs-templates designer workspace with live preview, presets & exports."""

    def __init__(
        self,
        parent: QWidget | None,
        airfoil_name: str,
        geom: NormalizedAirfoil,
        *,
        note: str = "",
        settings: RibSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self._geom = geom
        self._airfoil_name = (airfoil_name or "Airfoil").strip() or "Airfoil"
        self._note = note or ""
        self._settings = copy.deepcopy(settings) if settings is not None else default_rib_settings(self._airfoil_name)
        self._settings.airfoil_name = self._airfoil_name
        self._layout: RibLayout | None = None
        self._loading = True
        self._chord_unit = "mm"

        self.setWindowTitle(f"Begin printing a rib or a template — {self._airfoil_name}")
        self.resize(1320, 900)
        self.setMinimumSize(1000, 700)

        root = QVBoxLayout(self)
        header = QHBoxLayout()
        title = QLabel("Begin printing — Ribs-templates designer", self)
        font = QFont(title.font())
        font.setPointSize(font.pointSize() + 4)
        font.setBold(True)
        title.setFont(font)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(QLabel(f"Airfoil: {self._airfoil_name}", self))
        root.addLayout(header)
        if self._note:
            note_lbl = QLabel(self._note, self)
            note_lbl.setStyleSheet("color: #667085;")
            note_lbl.setWordWrap(True)
            root.addWidget(note_lbl)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, 1)

        # ---------------- Left scrollable controls ----------------
        scroll = QScrollArea(splitter)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(430)
        scroll.setMaximumWidth(600)
        panel = QWidget(scroll)
        left = QVBoxLayout(panel)
        left.setSpacing(10)

        # --- Airfoil & drawing ---
        box = QGroupBox("Airfoil & drawing", panel)
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(8)
        name_lbl = QLabel(self._airfoil_name, panel)
        f = QFont(name_lbl.font())
        f.setBold(True)
        name_lbl.setFont(f)
        grid.addWidget(QLabel("Airfoil name:", panel), 0, 0)
        grid.addWidget(name_lbl, 0, 1, 1, 4)

        grid.addWidget(QLabel("Chord:", panel), 1, 0)
        self.chord_spin = QDoubleSpinBox(panel)
        self.chord_spin.setRange(0.01, 10000.0)
        self.chord_spin.setDecimals(2)
        self.chord_spin.setValue(self._settings.chord_mm)
        self.chord_spin.setSuffix(" mm")
        grid.addWidget(self.chord_spin, 1, 1)
        self.unit_combo = QComboBox(panel)
        self.unit_combo.addItems(["mm", "inches"])
        grid.addWidget(self.unit_combo, 1, 2)
        grid.setColumnStretch(3, 1)

        self.chk_skin = QCheckBox("Draw skin", panel)
        self.chk_contour = QCheckBox("Draw airfoil contour too", panel)
        grid.addWidget(self.chk_skin, 2, 0, 1, 2)
        grid.addWidget(self.chk_contour, 2, 2, 1, 2)

        self.upper_skin_spin = self._dspin(self._settings.upper_skin_mm, 0.0, 100.0, suffix=" mm")
        self.lower_skin_spin = self._dspin(self._settings.lower_skin_mm, 0.0, 100.0, suffix=" mm")
        grid.addWidget(QLabel("Upper skin thickness:", panel), 3, 0)
        grid.addWidget(self.upper_skin_spin, 3, 1)
        grid.addWidget(QLabel("Lower skin thickness:", panel), 4, 0)
        grid.addWidget(self.lower_skin_spin, 4, 1)
        grid.addWidget(QLabel("Drawing thickness:", panel), 5, 0)
        self.draw_thickness_spin = self._dspin(self._settings.drawing_thickness_mm, 0.01, 10.0, suffix=" mm", step=0.05, decimals=2)
        grid.addWidget(self.draw_thickness_spin, 5, 1)

        self.chk_chord_line = QCheckBox("Draw chord line", panel)
        self.chk_math = QCheckBox("Math interpolation", panel)
        self.chk_info = QCheckBox("Show airfoil name, info etc.", panel)
        grid.addWidget(self.chk_chord_line, 6, 0, 1, 2)
        grid.addWidget(self.chk_math, 6, 2, 1, 2)
        grid.addWidget(self.chk_info, 7, 0, 1, 2)
        left.addWidget(box)

        # --- Rib components buttons ---
        box2 = QGroupBox("Rib components, lightening holes, building tabs & template", panel)
        v2 = QVBoxLayout(box2)
        self.btn_components = QPushButton("Rib components management (leading edge, trailing edge, spars)", panel)
        self.btn_components.clicked.connect(self._open_components)
        v2.addWidget(self.btn_components)
        self.components_summary = QLabel("", panel)
        self.components_summary.setStyleSheet("color: #667085;")
        self.components_summary.setWordWrap(True)
        v2.addWidget(self.components_summary)

        row = QHBoxLayout()
        self.btn_lightening = QPushButton("Rib lightening management", panel)
        self.btn_lightening.clicked.connect(self._open_lightening)
        row.addWidget(self.btn_lightening)
        self.btn_tabs = QPushButton("Building tabs management", panel)
        self.btn_tabs.clicked.connect(self._open_tabs)
        row.addWidget(self.btn_tabs)
        v2.addLayout(row)
        self.lightening_summary = QLabel("", panel)
        self.lightening_summary.setStyleSheet("color: #667085;")
        self.tabs_summary = QLabel("", panel)
        self.tabs_summary.setStyleSheet("color: #667085;")
        self.tabs_summary.setWordWrap(True)
        v2.addWidget(self.lightening_summary)
        v2.addWidget(self.tabs_summary)

        self.btn_template = QPushButton("Template management (foam cutting)", panel)
        self.btn_template.clicked.connect(self._open_template)
        v2.addWidget(self.btn_template)
        self.template_summary = QLabel("", panel)
        self.template_summary.setStyleSheet("color: #667085;")
        self.template_summary.setWordWrap(True)
        v2.addWidget(self.template_summary)
        left.addWidget(box2)

        # --- Export / print ---
        box3 = QGroupBox("Export & print", panel)
        g3 = QGridLayout(box3)
        g3.addWidget(QLabel("DXF version:", panel), 0, 0)
        self.dxf_version_combo = QComboBox(panel)
        self.dxf_version_combo.addItems(["R2000", "R12"])
        g3.addWidget(self.dxf_version_combo, 0, 1)
        self.btn_dxf = QPushButton("Export DXF…", panel)
        self.btn_dxf.clicked.connect(lambda: self.export_dxf())
        g3.addWidget(self.btn_dxf, 0, 2)
        g3.addWidget(QLabel("PDF page:", panel), 1, 0)
        self.pdf_page_combo = QComboBox(panel)
        self.pdf_page_combo.addItems(["A4", "Letter"])
        g3.addWidget(self.pdf_page_combo, 1, 1)
        self.btn_pdf = QPushButton("Export 1:1 PDF…", panel)
        self.btn_pdf.clicked.connect(lambda: self.export_pdf())
        g3.addWidget(self.btn_pdf, 1, 2)
        self.btn_print = QPushButton("Print…", panel)
        self.btn_print.clicked.connect(self.print_drawing)
        g3.addWidget(self.btn_print, 2, 0, 1, 3)
        left.addWidget(box3)

        # --- Presets ---
        box4 = QGroupBox("Preset", panel)
        h4 = QHBoxLayout(box4)
        self.btn_save = QPushButton("Save as…", panel)
        self.btn_save.clicked.connect(lambda: self._save_preset_dialog())
        self.btn_load = QPushButton("Load from…", panel)
        self.btn_load.clicked.connect(lambda: self._load_preset_dialog())
        h4.addWidget(self.btn_save)
        h4.addWidget(self.btn_load)
        left.addWidget(box4)
        left.addStretch(1)

        scroll.setWidget(panel)
        splitter.addWidget(scroll)

        # ---------------- Right live preview ----------------
        right = QWidget(splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 0, 0, 0)
        caption = QLabel("Live preview — rib / template in true mm proportions (locked aspect ratio):", right)
        caption.setStyleSheet("color: #344054; font-weight: 600;")
        right_layout.addWidget(caption)
        self.preview = RibPreviewWidget(right, min_height=420)
        right_layout.addWidget(self.preview, 1)
        self.summary_label = QLabel("", right)
        self.summary_label.setStyleSheet("color: #667085;")
        self.summary_label.setWordWrap(True)
        right_layout.addWidget(self.summary_label)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([480, 820])

        # ---------------- Bottom buttons ----------------
        bottom = QHBoxLayout()
        self.status_label = QLabel("", self)
        self.status_label.setStyleSheet("color: #1d4ed8;")
        bottom.addWidget(self.status_label, 1)
        self.ok_btn = QPushButton("OK", self)
        self.ok_btn.clicked.connect(self.accept)
        self.cancel_btn = QPushButton("Cancel", self)
        self.cancel_btn.clicked.connect(self.reject)
        bottom.addWidget(self.ok_btn)
        bottom.addWidget(self.cancel_btn)
        root.addLayout(bottom)

        # ---------------- Signals ----------------
        self.chord_spin.valueChanged.connect(self._on_controls_changed)
        self.unit_combo.currentIndexChanged.connect(self._on_unit_changed)
        self.upper_skin_spin.valueChanged.connect(self._on_controls_changed)
        self.lower_skin_spin.valueChanged.connect(self._on_controls_changed)
        self.draw_thickness_spin.valueChanged.connect(self._on_controls_changed)
        for w in (self.chk_skin, self.chk_contour, self.chk_chord_line, self.chk_math, self.chk_info):
            w.toggled.connect(self._on_controls_changed)

        self._sync_controls_from_settings()
        self._loading = False
        self._refresh_preview()

    # ------------------------------------------------------------ helpers --
    @staticmethod
    def _dspin(value: float, minimum: float, maximum: float, *, suffix: str = " mm",
               step: float = 0.25, decimals: int = 2) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setSuffix(suffix)
        spin.setValue(float(value))
        return spin

    @staticmethod
    def _safe_filename(name: str) -> str:
        cleaned = "".join(c if c.isalnum() or c in " -_." else "_" for c in name).strip(" .")
        return cleaned or "airfoil"

    def result_settings(self) -> RibSettings:
        return copy.deepcopy(self._settings)

    # -------------------------------------------------- settings <-> controls --
    def _sync_controls_from_settings(self) -> None:
        s = self._settings
        self._loading = True
        unit = self._chord_unit
        self.unit_combo.blockSignals(True)
        self.unit_combo.setCurrentText(unit)
        self.unit_combo.blockSignals(False)
        if unit == "inches":
            self.chord_spin.setDecimals(3)
            self.chord_spin.setSingleStep(0.1)
            self.chord_spin.setSuffix(" in")
            self.chord_spin.setRange(0.01, 500.0)
            self.chord_spin.setValue(s.chord_mm / INCH_MM)
        else:
            self.chord_spin.setDecimals(2)
            self.chord_spin.setSingleStep(1.0)
            self.chord_spin.setSuffix(" mm")
            self.chord_spin.setRange(0.01, 10000.0)
            self.chord_spin.setValue(s.chord_mm)
        self.chk_skin.setChecked(s.draw_skin)
        self.chk_contour.setChecked(s.draw_contour)
        self.upper_skin_spin.setValue(s.upper_skin_mm)
        self.lower_skin_spin.setValue(s.lower_skin_mm)
        self.draw_thickness_spin.setValue(s.drawing_thickness_mm)
        self.chk_chord_line.setChecked(s.draw_chord_line)
        self.chk_math.setChecked(s.math_interpolation)
        self.chk_info.setChecked(s.show_info)
        self._loading = False

    def _on_unit_changed(self, *_args) -> None:
        if self._loading:
            return
        new_unit = self.unit_combo.currentText()
        if new_unit == self._chord_unit:
            return
        mm = self._settings.chord_mm
        self._chord_unit = new_unit
        self._sync_controls_from_settings()
        self._refresh_preview()
        self.status_label.setText(f"Chord shown in {new_unit} ({mm:.2f} mm internally).")

    def _on_controls_changed(self, *_args) -> None:
        if self._loading:
            return
        s = self._settings
        displayed = float(self.chord_spin.value())
        s.chord_mm = displayed * INCH_MM if self._chord_unit == "inches" else displayed
        s.draw_skin = self.chk_skin.isChecked()
        s.draw_contour = self.chk_contour.isChecked()
        s.upper_skin_mm = float(self.upper_skin_spin.value())
        s.lower_skin_mm = float(self.lower_skin_spin.value())
        s.drawing_thickness_mm = float(self.draw_thickness_spin.value())
        s.draw_chord_line = self.chk_chord_line.isChecked()
        s.math_interpolation = self.chk_math.isChecked()
        s.show_info = self.chk_info.isChecked()
        self._refresh_preview()

    # ------------------------------------------------------------ preview --
    def _refresh_preview(self) -> None:
        self._settings.airfoil_name = self._airfoil_name
        try:
            layout = build_rib_layout(self._geom, self._settings)
        except Exception as exc:  # noqa: BLE001
            self._layout = None
            self.preview.clear()
            self.summary_label.setText(f"Preview error: {exc}")
            return
        self._layout = layout
        self.preview.set_layout(layout)
        minx, miny, maxx, maxy = layout.bbox
        self.summary_label.setText(
            f"Chord {layout.chord_mm:.2f} mm  ·  drawing bbox {maxx - minx:.1f} × {maxy - miny:.1f} mm  ·  "
            f"outer contour {layout.outer_closed.shape[0] - 1} pts  ·  spars {len(layout.spars)}  ·  "
            f"holes {len(layout.holes)}  ·  tabs {len(layout.tab_polygons)}  ·  "
            f"template {'on' if layout.template is not None else 'off'}"
        )
        self._refresh_summaries()

    def _refresh_summaries(self) -> None:
        s = self._settings
        c = s.components
        prim = sum(1 for p in c.primary_spars[:8] if p.draw)
        extra = sum(1 for e in c.extra_spars[:20] if e.draw)
        le = f"on (wle {c.wle_mm:g} mm, hle {c.hle_mm:g} mm, {c.le_shape})" if c.draw_leading_edge else "off"
        te = f"on (wte {c.wte_mm:g} mm)" if c.draw_trailing_edge else "off"
        self.components_summary.setText(
            f"Leading edge: {le}  ·  Trailing edge: {te}  ·  Primary spars: {prim}/8  ·  More spars: {extra}/20"
        )
        holes = sum(1 for h in s.lightening_holes[:7] if h.draw)
        self.lightening_summary.setText(f"Lightening holes: {holes}/7 drawn")
        t = s.building_tabs
        self.tabs_summary.setText(
            "Building tabs: off"
            if not t.draw
            else f"Building tabs: on — {t.building_type}, incidence {t.incidence_deg:g}°, h {t.h_mm:g} mm"
        )
        f = s.template
        self.template_summary.setText(
            "Foam template: off"
            if not f.draw
            else f"Foam template: on — w1 {f.w1_mm:g} mm, w2 {f.w2_mm:g} mm, h {f.h_mm:g} mm, "
                 f"alpha {f.alpha_deg:g}°, stations 0..{f.station_lines}"
        )

    # --------------------------------------------------------- sub-dialogs --
    def _open_subdialog(self, dialog_cls) -> None:
        original = copy.deepcopy(self._settings)
        dlg = dialog_cls(self, self._geom, copy.deepcopy(self._settings), live_callback=self._apply_live_settings)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._settings = copy.deepcopy(dlg.result_settings())
            self._settings.airfoil_name = self._airfoil_name
        else:
            self._settings = original
        self._sync_controls_from_settings()
        self._refresh_preview()

    def _apply_live_settings(self, new_settings: RibSettings) -> None:
        self._settings = copy.deepcopy(new_settings)
        self._settings.airfoil_name = self._airfoil_name
        self._refresh_preview()

    def _open_components(self) -> None:
        self._open_subdialog(RibComponentsDialog)

    def _open_lightening(self) -> None:
        self._open_subdialog(LighteningDialog)

    def _open_tabs(self) -> None:
        self._open_subdialog(BuildingTabsDialog)

    def _open_template(self) -> None:
        self._open_subdialog(TemplateSettingsDialog)

    # -------------------------------------------------------------- presets --
    def save_preset(self, path: str | Path) -> Path:
        self._settings.airfoil_name = self._airfoil_name
        p = save_rib_preset(path, self._settings)
        self.status_label.setText(f"Preset saved: {p}")
        return p

    def load_preset(self, path: str | Path) -> None:
        loaded = load_rib_preset(path)
        loaded.airfoil_name = self._airfoil_name
        self._settings = loaded
        self._sync_controls_from_settings()
        self._refresh_preview()
        self.status_label.setText(f"Preset loaded: {path}")

    def _save_preset_dialog(self) -> None:
        default = exports_dir() / f"{self._safe_filename(self._airfoil_name)}_rib_preset.json"
        path, _ = QFileDialog.getSaveFileName(self, "Save rib preset", str(default), "Rib preset (*.json)")
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() != ".json":
            p = p.with_suffix(".json")
        try:
            self.save_preset(p)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Save preset", str(exc))

    def _load_preset_dialog(self) -> None:
        start = exports_dir()
        path, _ = QFileDialog.getOpenFileName(
            self, "Load rib preset", str(start if start.exists() else PROJECT_ROOT), "Rib preset (*.json);;All files (*)"
        )
        if not path:
            return
        try:
            self.load_preset(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Load preset", str(exc))

    # -------------------------------------------------------------- exports --
    def export_dxf(self, path: str | Path | None = None, *, version: str | None = None) -> Path | None:
        if self._layout is None:
            self._refresh_preview()
        if self._layout is None:
            return None
        if path is None:
            default = exports_dir() / f"{self._safe_filename(self._airfoil_name)}_rib.dxf"
            path, _ = QFileDialog.getSaveFileName(self, "Export rib DXF", str(default), "AutoCAD DXF (*.dxf)")
            if not path:
                return None
        p = Path(path)
        if p.suffix.lower() != ".dxf":
            p = p.with_suffix(".dxf")
        ver = version or self.dxf_version_combo.currentText()
        try:
            export_rib_dxf(p, self._layout, version=ver)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Export DXF", str(exc))
            return None
        self.status_label.setText(f"DXF exported ({ver}, true mm): {p}")
        return p

    def export_pdf(self, path: str | Path | None = None, *, page: str | None = None) -> Path | None:
        if self._layout is None:
            self._refresh_preview()
        if self._layout is None:
            return None
        if path is None:
            pg_name = page or self.pdf_page_combo.currentText()
            default = exports_dir() / f"{self._safe_filename(self._airfoil_name)}_rib_1to1_{pg_name}.pdf"
            path, _ = QFileDialog.getSaveFileName(self, "Export 1:1 tiled PDF", str(default), "PDF document (*.pdf)")
            if not path:
                return None
        p = Path(path)
        if p.suffix.lower() != ".pdf":
            p = p.with_suffix(".pdf")
        pg_name = page or self.pdf_page_combo.currentText()
        try:
            out, tiles = export_rib_pdf(p, self._layout, page=pg_name, margin_mm=10.0, title=self._airfoil_name)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Export PDF", str(exc))
            return None
        self.status_label.setText(f"1:1 PDF exported ({pg_name}, {len(tiles)} page(s), 10 mm margins): {out}")
        return out

    def print_drawing(self) -> Path | None:
        """Generate a temporary 1:1 tiled PDF and send it to the OS printer."""
        if self._layout is None:
            self._refresh_preview()
        if self._layout is None:
            return None
        pg_name = self.pdf_page_combo.currentText()
        tmp = Path(tempfile.gettempdir()) / f"foilcraft_rib_{self._safe_filename(self._airfoil_name)}_1to1.pdf"
        try:
            out, tiles = export_rib_pdf(tmp, self._layout, page=pg_name, margin_mm=10.0, title=self._airfoil_name)
            print_pdf_file(out)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Print", str(exc))
            return None
        self.status_label.setText(
            f"1:1 print job generated ({len(tiles)} {pg_name} page(s)): {out} — sent to default printer/viewer."
        )
        return out
