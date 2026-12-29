"""Phase 3A dialogs: generators, graphical editors, comparison, blending and XFoil tools.

Qt-only layer; every geometric operation lives in :mod:`src.geometry` and is
unit-tested there.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src import db
from src.airfoil_io import parse_airfoil_text, format_selig_dat
from src.dialogs import _bold, _metric_readout, _unique_name
from src.geometry import (
    NormalizedAirfoil,
    adjust_coordinates,
    airfoil_from_control_points,
    airfoil_from_thickness_camber,
    blend_airfoils,
    blend_front_rear,
    blend_shape_camber,
    blend_upper_lower,
    combine_thickness_camber,
    combine_upper_lower,
    generate_naca4,
    generate_naca5,
    modify_airfoil,
    normalize_airfoil,
    normalized_from_selig,
    repanel_airfoil,
    roughness_report,
    smooth_airfoil,
    smooth_panel_distribution,
)
from src.plot_widget import AirfoilPlot

COMPARE_COLORS = [
    "#1d4ed8", "#d92d20", "#059669", "#f79009", "#7c3aed",
    "#0891b2", "#db2777", "#65a30d", "#475569", "#b45309",
]


# --------------------------------------------------------------------------- #
# Base dialog: preview + metrics + save-as-new-airfoil fields
# --------------------------------------------------------------------------- #
class PreviewSaveDialog(QDialog):
    """Common layout for dialogs that build a new airfoil and save it to the DB."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        title: str,
        subtitle: str,
        existing_names: set[str],
        default_name: str,
        default_note: str,
        resize: tuple[int, int] = (1060, 700),
        preview_min_height: int = 320,
    ) -> None:
        super().__init__(parent)
        self._existing_lower = {n.lower() for n in existing_names}
        self._result_geom: NormalizedAirfoil | None = None
        self.setWindowTitle(title)
        self.resize(*resize)

        root = QVBoxLayout(self)
        title_label = QLabel(title, self)
        _bold(title_label, 4)
        root.addWidget(title_label)
        if subtitle:
            sub = QLabel(subtitle, self)
            sub.setStyleSheet("color: #667085;")
            sub.setWordWrap(True)
            root.addWidget(sub)

        body = QHBoxLayout()
        body.setSpacing(12)

        left = QVBoxLayout()
        self._left_layout = left
        self.preview = AirfoilPlot(self, min_height=preview_min_height)
        left.addWidget(self.preview, 1)
        self.thickness_label = QLabel("", self)
        self.camber_label = QLabel("", self)
        self.extra_label = QLabel("", self)
        self.extra_label.setStyleSheet("color: #667085;")
        self.extra_label.setWordWrap(True)
        left.addWidget(self.thickness_label)
        left.addWidget(self.camber_label)
        left.addWidget(self.extra_label)
        body.addLayout(left, 3)

        controls = QVBoxLayout()
        controls.setSpacing(10)
        self.controls_layout = controls
        self._build_controls(controls)

        save_box = QGroupBox("Save as new airfoil", self)
        save_form = QFormLayout(save_box)
        self.name_edit = QLineEdit(_unique_name(default_name, self._existing_lower), self)
        self.note_edit = QLineEdit(default_note, self)
        save_form.addRow("New name:", self.name_edit)
        save_form.addRow("Note:", self.note_edit)
        controls.addWidget(save_box)
        controls.addStretch(1)
        body.addLayout(controls, 2)
        root.addLayout(body, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Save as new airfoil")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    # -- subclass hooks ------------------------------------------------------
    def _build_controls(self, layout: QVBoxLayout) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _update(self, *_args) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    # -- helpers -------------------------------------------------------------
    def _show_result(
        self,
        geom: NormalizedAirfoil,
        *,
        overlay_base: NormalizedAirfoil | None = None,
        extra: str = "",
        clear_on_error: bool = False,
    ) -> None:
        self._result_geom = geom
        if overlay_base is not None:
            self.preview.show_overlay(overlay_base, geom)
        else:
            self.preview.show_airfoil(geom)
        t_text, c_text = _metric_readout(geom)
        self.thickness_label.setText(t_text)
        self.camber_label.setText(c_text)
        self.extra_label.setStyleSheet("color: #667085;")
        self.extra_label.setText(extra)

    def _show_error(self, message: str) -> None:
        self._result_geom = None
        self.preview.clear()
        self.thickness_label.setText("")
        self.camber_label.setText("")
        self.extra_label.setStyleSheet("color: #b42318;")
        self.extra_label.setText(message)

    def accept(self) -> None:  # noqa: D401
        if self._result_geom is None:
            QMessageBox.warning(self, "Invalid airfoil", "No valid airfoil geometry to save.")
            return
        name = " ".join(self.name_edit.text().split())
        if not name:
            QMessageBox.warning(self, "Name required", "Please enter a name for the new airfoil.")
            return
        if name.lower() in self._existing_lower:
            QMessageBox.warning(
                self,
                "Duplicate name",
                f"An airfoil named {name!r} already exists. Choose another name.",
            )
            return
        super().accept()

    def new_name(self) -> str:
        return " ".join(self.name_edit.text().split())

    def new_note(self) -> str:
        return " ".join(self.note_edit.text().split())

    def result_geometry(self) -> NormalizedAirfoil:
        assert self._result_geom is not None
        return self._result_geom


# --------------------------------------------------------------------------- #
# Management > New airfoil...
# --------------------------------------------------------------------------- #
class NewAirfoilDialog(PreviewSaveDialog):
    """Create a new airfoil by pasting / editing X/Y coordinate pairs."""

    def __init__(self, parent, existing_names: set[str]) -> None:
        default_geom = generate_naca4(0.0, 4.0, 12.0)
        coords_text = "\n".join(format_selig_dat("NACA 0012", default_geom.selig).strip().splitlines()[1:])
        self._default_text = coords_text
        super().__init__(
            parent,
            title="New airfoil",
            subtitle=(
                "Enter the airfoil name, note and X/Y coordinates. Paste Selig order "
                "(TE → LE → TE) or Lednicer blocks (upper block, blank line, lower block). "
                "Coordinates are normalised to unit-chord Selig format on save."
            ),
            existing_names=existing_names,
            default_name="New airfoil",
            default_note="",
        )
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._update)
        self.coords_edit.textChanged.connect(lambda *_: self._timer.start())
        self._update()

    def _build_controls(self, layout: QVBoxLayout) -> None:
        box = QGroupBox("X / Y coordinates", self)
        v = QVBoxLayout(box)
        self.coords_edit = QPlainTextEdit(self)
        self.coords_edit.setPlainText(self._default_text)
        self.coords_edit.setPlaceholderText("1.0000000 0.0000000\n0.5000000 0.0600000\n...")
        self.coords_edit.setMinimumHeight(340)
        self.coords_edit.setStyleSheet("font-family: Consolas, 'Courier New', monospace; font-size: 9pt;")
        v.addWidget(self.coords_edit)
        layout.addWidget(box, 1)

    def _update(self, *_args) -> None:
        text = self.coords_edit.toPlainText()
        if len(text) > 200_000:
            self._show_error("Coordinate text is too long.")
            return
        try:
            parsed = parse_airfoil_text(text, default_name="Pasted airfoil")
            geom = normalize_airfoil(parsed.upper_points, parsed.lower_points, adjust_chord=True)
        except Exception as exc:  # noqa: BLE001
            self._show_error(f"Coordinate error: {exc}")
            return
        self._show_result(
            geom,
            extra=(
                f"Detected {parsed.format.capitalize()} layout · "
                f"{len(parsed.upper_points)} upper + {len(parsed.lower_points)} lower raw points · "
                f"normalised to {geom.selig.shape[0]} Selig points"
            ),
        )


# --------------------------------------------------------------------------- #
# Management > Generate new NACA airfoil...
# --------------------------------------------------------------------------- #
class NacaGeneratorDialog(PreviewSaveDialog):
    """NACA 4-digit / 5-digit parametric generator with live preview."""

    def __init__(self, parent, existing_names: set[str]) -> None:
        super().__init__(
            parent,
            title="Generate new NACA airfoil",
            subtitle="Parametric NACA 4-digit and 5-digit generator with live preview. Save creates a new user airfoil.",
            existing_names=existing_names,
            default_name="NACA 2412",
            default_note="Generated with NACA parametric generator",
        )
        self._auto_name = True
        self.name_edit.textEdited.connect(lambda *_: setattr(self, "_auto_name", False))
        self._update()

    def _build_controls(self, layout: QVBoxLayout) -> None:
        form = QFormLayout()
        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem("NACA 4-digit", 4)
        self.mode_combo.addItem("NACA 5-digit", 5)
        form.addRow("Series:", self.mode_combo)
        layout.addLayout(form)

        self.four_box = QGroupBox("NACA 4-digit parameters", self)
        f4 = QFormLayout(self.four_box)
        self.camber_spin = QDoubleSpinBox(self)
        self.camber_spin.setRange(0.0, 9.5)
        self.camber_spin.setDecimals(1)
        self.camber_spin.setSingleStep(0.1)
        self.camber_spin.setValue(2.0)
        self.camber_spin.setSuffix(" % chord")
        self.pos_spin = QDoubleSpinBox(self)
        self.pos_spin.setRange(0.5, 9.5)
        self.pos_spin.setDecimals(1)
        self.pos_spin.setSingleStep(0.5)
        self.pos_spin.setValue(4.0)
        self.pos_spin.setSuffix(" tenths of chord")
        self.thick_spin = QDoubleSpinBox(self)
        self.thick_spin.setRange(1.0, 40.0)
        self.thick_spin.setDecimals(1)
        self.thick_spin.setSingleStep(0.5)
        self.thick_spin.setValue(12.0)
        self.thick_spin.setSuffix(" % chord")
        f4.addRow("Max camber (m):", self.camber_spin)
        f4.addRow("Camber position (p):", self.pos_spin)
        f4.addRow("Max thickness (t):", self.thick_spin)
        layout.addWidget(self.four_box)

        self.five_box = QGroupBox("NACA 5-digit code", self)
        f5 = QFormLayout(self.five_box)
        self.code_edit = QLineEdit("23012", self)
        self.code_edit.setMaxLength(5)
        self.code_edit.setPlaceholderText("e.g. 23012")
        f5.addRow("5-digit designation:", self.code_edit)
        hint = QLabel("Digit 1 = design Cl; digits 2–3 = camber position; digits 4–5 = thickness %.", self)
        hint.setStyleSheet("color: #667085;")
        hint.setWordWrap(True)
        f5.addRow(hint)
        layout.addWidget(self.five_box)

        for w in (self.camber_spin, self.pos_spin, self.thick_spin):
            w.valueChanged.connect(self._update)
        self.code_edit.textChanged.connect(self._update)
        self.five_box.setVisible(False)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

    def _on_mode_changed(self, *_args) -> None:
        is4 = self.mode_combo.currentData() == 4
        self.four_box.setVisible(is4)
        self.five_box.setVisible(not is4)
        self._update()

    def _update(self, *_args) -> None:
        mode = self.mode_combo.currentData()
        try:
            if mode == 4:
                m = float(self.camber_spin.value())
                p = float(self.pos_spin.value())
                t = float(self.thick_spin.value())
                geom = generate_naca4(m, p, t)
                code = f"NACA {int(round(m))}{int(round(p))}{int(round(t)):02d}"
                detail = f"Generated 4-digit section {code}"
            else:
                code_in = self.code_edit.text().strip()
                geom = generate_naca5(code_in)
                code = f"NACA {code_in}"
                detail = f"Generated 5-digit section {code}"
        except Exception as exc:  # noqa: BLE001
            self._show_error(f"NACA generator: {exc}")
            return
        if self._auto_name:
            self.name_edit.setText(_unique_name(code, self._existing_lower))
        self._show_result(geom, extra=detail)


# --------------------------------------------------------------------------- #
# Management > Modify selected airfoil (target thickness / camber / TE gap)
# --------------------------------------------------------------------------- #
class TargetModifyDialog(PreviewSaveDialog):
    """Scale max thickness %, max camber % and trailing-edge thickness to targets."""

    def __init__(self, parent, summary: db.AirfoilSummary, base_geom: NormalizedAirfoil, existing_names: set[str]) -> None:
        self._summary = summary
        self._base = base_geom
        super().__init__(
            parent,
            title=f"Modify selected airfoil — {summary.name}",
            subtitle="Enter target maximum thickness, maximum camber and trailing-edge thickness (gap). The original is kept; the result is saved as a new airfoil.",
            existing_names=existing_names,
            default_name=f"{summary.name} (modified)",
            default_note=f"Modified from {summary.name} (thickness/camber/TE targets)",
        )
        self._update()

    def _build_controls(self, layout: QVBoxLayout) -> None:
        box = QGroupBox("Target dimensions", self)
        form = QFormLayout(box)
        self.thick_spin = QDoubleSpinBox(self)
        self.thick_spin.setRange(0.5, 60.0)
        self.thick_spin.setDecimals(2)
        self.thick_spin.setSingleStep(0.25)
        self.thick_spin.setSuffix(" % chord")
        self.thick_spin.setValue(self._base.max_thickness_pct)
        self.camber_spin = QDoubleSpinBox(self)
        self.camber_spin.setRange(0.0, 30.0)
        self.camber_spin.setDecimals(2)
        self.camber_spin.setSingleStep(0.1)
        self.camber_spin.setSuffix(" % chord")
        self.camber_spin.setValue(self._base.max_camber_pct)
        self.te_spin = QDoubleSpinBox(self)
        self.te_spin.setRange(0.0, 25.0)
        self.te_spin.setDecimals(2)
        self.te_spin.setSingleStep(0.05)
        self.te_spin.setSuffix(" % chord")
        self.te_spin.setValue(min(max(self._base.te_gap_pct, 0.0), 25.0))
        self.current_label = QLabel(
            f"Current: thickness {self._base.max_thickness_pct:.2f}% · "
            f"camber {self._base.max_camber_pct:.2f}% · TE gap {self._base.te_gap_pct:.3f}%",
            self,
        )
        self.current_label.setStyleSheet("color: #667085;")
        self.current_label.setWordWrap(True)
        form.addRow(self.current_label)
        form.addRow("Max thickness:", self.thick_spin)
        form.addRow("Max camber:", self.camber_spin)
        form.addRow("Trailing-edge gap/thickness:", self.te_spin)
        layout.addWidget(box)
        for w in (self.thick_spin, self.camber_spin, self.te_spin):
            w.valueChanged.connect(self._update)

    def _update(self, *_args) -> None:
        base = self._base
        t_scale = 100.0 * float(self.thick_spin.value()) / max(base.max_thickness_pct, 1e-9)
        notes = []
        if base.max_camber_pct > 0.05:
            c_scale = 100.0 * float(self.camber_spin.value()) / base.max_camber_pct
        else:
            c_scale = 100.0
            if self.camber_spin.value() > 0.01:
                notes.append("Symmetric source: camber cannot be increased by scaling (use the graphical camber tool).")
        try:
            geom = modify_airfoil(base, thickness_scale_pct=t_scale, camber_scale_pct=c_scale, te_gap_pct=float(self.te_spin.value()))
        except Exception as exc:  # noqa: BLE001
            self._show_error(str(exc))
            return
        dt = geom.max_thickness_pct - base.max_thickness_pct
        dc = geom.max_camber_pct - base.max_camber_pct
        extra = (
            f"Δ thickness {dt:+.2f} pts  |  Δ camber {dc:+.2f} pts  |  TE gap {geom.te_gap_pct:.3f}%"
        )
        if notes:
            extra += "  |  " + " ".join(notes)
        self._show_result(geom, overlay_base=base, extra=extra)


# --------------------------------------------------------------------------- #
# Draggable control-point support (graphical editors)
# --------------------------------------------------------------------------- #
class _DragSupportMixin:
    """Viewport event filter handling dragging of control-point handles in pyqtgraph."""

    def _init_drag_support(self) -> None:
        self._handles: list[tuple[str, int]] = []
        self._dragging: tuple[str, int] | None = None
        self._handles_enabled = True
        self.preview.plot.viewport().installEventFilter(self)

    @staticmethod
    def _event_pixel(event) -> QPointF:
        pos = event.position() if hasattr(event, "position") else event.pos()
        return pos if isinstance(pos, QPointF) else QPointF(pos)

    def _handle_pixel(self, x: float, y: float) -> QPointF:
        plot = self.preview.plot
        scene = plot.getViewBox().mapViewToScene(QPointF(float(x), float(y)))
        p = plot.mapFromScene(scene)
        return QPointF(p)

    def _handle_position(self, series: str, index: int) -> tuple[float, float]:  # pragma: no cover - abstract
        raise NotImplementedError

    def _drag_handle(self, series: str, index: int, x: float, y: float) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if getattr(self, "_handles_enabled", False) and obj is self.preview.plot.viewport():
            et = event.type()
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                px = self._event_pixel(event)
                best = None
                best_dist = 15.0
                for series, index in self._handles:
                    hx, hy = self._handle_position(series, index)
                    hp = self._handle_pixel(hx, hy)
                    dist = float(np.hypot(hp.x() - px.x(), hp.y() - px.y()))
                    if dist < best_dist:
                        best_dist = dist
                        best = (series, index)
                if best is not None:
                    self._dragging = best
                    return True
            elif et == QEvent.Type.MouseMove and self._dragging is not None:
                px = self._event_pixel(event)
                scene = self.preview.plot.mapToScene(px.toPoint())
                view = self.preview.plot.getViewBox().mapSceneToView(scene)
                self._drag_handle(self._dragging[0], self._dragging[1], float(view.x()), float(view.y()))
                return True
            elif et == QEvent.Type.MouseButtonRelease and self._dragging is not None:
                self._dragging = None
                return True
        return super().eventFilter(obj, event)


# --------------------------------------------------------------------------- #
# Management > Modify selected airfoil graphically (upper/lower spline points)
# --------------------------------------------------------------------------- #
class GraphicalModifyDialog(_DragSupportMixin, PreviewSaveDialog):
    """Drag upper/lower spline control points directly on the pyqtgraph canvas."""

    STATIONS = np.array(
        [0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0]
    )

    def __init__(self, parent, summary: db.AirfoilSummary, base_geom: NormalizedAirfoil, existing_names: set[str]) -> None:
        self._summary = summary
        self._base = base_geom
        self._x_ctrl = self.STATIONS.copy()
        self._upper_ctrl = np.interp(self._x_ctrl, base_geom.x, base_geom.y_upper)
        self._lower_ctrl = np.interp(self._x_ctrl, base_geom.x, base_geom.y_lower)
        self._upper_ctrl[0] = 0.0
        self._lower_ctrl[0] = 0.0
        super().__init__(
            parent,
            title=f"Modify selected airfoil graphically — {summary.name}",
            subtitle=(
                "Drag the red (upper) and green (lower) control points directly on the plot. "
                "The blue outline is rebuilt from a PCHIP spline through the points; grey dashed = original."
            ),
            existing_names=existing_names,
            default_name=f"{summary.name} (graphical)",
            default_note=f"Graphical control-point modification of {summary.name}",
            resize=(1080, 740),
        )
        self._init_drag_support()
        self._handles = [("upper", i) for i in range(len(self._x_ctrl))] + [
            ("lower", i) for i in range(len(self._x_ctrl))
        ]
        self._update()

    def _build_controls(self, layout: QVBoxLayout) -> None:
        info = QLabel(
            "Upper and lower control points are free to move vertically. "
            "The leading edge (x = 0) is pinned to (0, 0).",
            self,
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #667085;")
        layout.addWidget(info)
        self._reset_btn = QPushButton("Reset control points", self)
        self._reset_btn.clicked.connect(self._reset)
        layout.addWidget(self._reset_btn)

    def _reset(self) -> None:
        self._upper_ctrl = np.interp(self._x_ctrl, self._base.x, self._base.y_upper)
        self._lower_ctrl = np.interp(self._x_ctrl, self._base.x, self._base.y_lower)
        self._upper_ctrl[0] = 0.0
        self._lower_ctrl[0] = 0.0
        self._update()

    def _handle_position(self, series: str, index: int) -> tuple[float, float]:
        if series == "upper":
            return float(self._x_ctrl[index]), float(self._upper_ctrl[index])
        return float(self._x_ctrl[index]), float(self._lower_ctrl[index])

    def _drag_handle(self, series: str, index: int, x: float, y: float) -> None:
        if index == 0:
            return  # leading edge stays at (0, 0)
        y_clamped = float(np.clip(y, -0.6, 0.6))
        if series == "upper":
            self._upper_ctrl[index] = y_clamped
        else:
            self._lower_ctrl[index] = y_clamped
        self._update()

    def _update(self, *_args) -> None:
        try:
            geom = airfoil_from_control_points(self._x_ctrl, self._upper_ctrl, self._lower_ctrl)
        except Exception as exc:  # noqa: BLE001
            self._show_error(str(exc))
            return
        self._show_result(geom, overlay_base=self._base, extra="Drag a control point to reshape the section.")
        self._redraw_handles()

    def _redraw_handles(self) -> None:
        self.preview.plot.addItem(
            pg.ScatterPlotItem(
                self._x_ctrl, self._upper_ctrl, symbol="o", size=9,
                brush=pg.mkBrush("#d92d20"), pen=pg.mkPen("#ffffff"),
            )
        )
        self.preview.plot.addItem(
            pg.ScatterPlotItem(
                self._x_ctrl, self._lower_ctrl, symbol="o", size=9,
                brush=pg.mkBrush("#059669"), pen=pg.mkPen("#ffffff"),
            )
        )


# --------------------------------------------------------------------------- #
# Management > Modify external shape and camber graphically
# --------------------------------------------------------------------------- #
class ShapeCamberDialog(_DragSupportMixin, PreviewSaveDialog):
    """Drag thickness-distribution and mean-camber-line control points."""

    STATIONS = np.array(
        [0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0]
    )

    def __init__(self, parent, summary: db.AirfoilSummary, base_geom: NormalizedAirfoil, existing_names: set[str]) -> None:
        self._summary = summary
        self._base = base_geom
        self._x_ctrl = self.STATIONS.copy()
        base_t = base_geom.y_upper - base_geom.y_lower
        base_c = 0.5 * (base_geom.y_upper + base_geom.y_lower)
        self._thick_ctrl = np.clip(np.interp(self._x_ctrl, base_geom.x, base_t), 0.0, None)
        self._camber_ctrl = np.interp(self._x_ctrl, base_geom.x, base_c)
        self._camber_ctrl[0] = 0.0
        super().__init__(
            parent,
            title=f"Modify external shape and camber graphically — {summary.name}",
            subtitle=(
                "Red points = external thickness distribution (drag up/down to add/remove thickness); "
                "orange points = mean camber line (drag up/down to change camber). Grey dashed = original."
            ),
            existing_names=existing_names,
            default_name=f"{summary.name} (shape/camber)",
            default_note=f"Graphical thickness-distribution and camber-line edit of {summary.name}",
            resize=(1080, 740),
        )
        self._init_drag_support()
        self._handles = [("thickness", i) for i in range(1, len(self._x_ctrl))] + [
            ("camber", i) for i in range(1, len(self._x_ctrl))
        ]
        self._update()

    def _build_controls(self, layout: QVBoxLayout) -> None:
        info = QLabel(
            "Thickness handles sit on the upper surface at camber + thickness/2; camber handles sit on the mean line. "
            "The leading edge (x = 0) is pinned to (0, 0).",
            self,
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #667085;")
        layout.addWidget(info)
        self._reset_btn = QPushButton("Reset control points", self)
        self._reset_btn.clicked.connect(self._reset)
        layout.addWidget(self._reset_btn)

    def _reset(self) -> None:
        base_t = self._base.y_upper - self._base.y_lower
        base_c = 0.5 * (self._base.y_upper + self._base.y_lower)
        self._thick_ctrl = np.clip(np.interp(self._x_ctrl, self._base.x, base_t), 0.0, None)
        self._camber_ctrl = np.interp(self._x_ctrl, self._base.x, base_c)
        self._camber_ctrl[0] = 0.0
        self._update()

    def _handle_position(self, series: str, index: int) -> tuple[float, float]:
        x = float(self._x_ctrl[index])
        if series == "thickness":
            return x, float(self._camber_ctrl[index] + 0.5 * self._thick_ctrl[index])
        return x, float(self._camber_ctrl[index])

    def _drag_handle(self, series: str, index: int, x: float, y: float) -> None:
        y_clamped = float(np.clip(y, -0.6, 0.6))
        if series == "thickness":
            self._thick_ctrl[index] = max(0.0, 2.0 * (y_clamped - float(self._camber_ctrl[index])))
        else:
            # Camber handles sit directly on the mean camber line; thickness is untouched.
            self._camber_ctrl[index] = y_clamped
        self._update()

    def _update(self, *_args) -> None:
        try:
            geom = airfoil_from_thickness_camber(self._x_ctrl, self._thick_ctrl, self._camber_ctrl)
        except Exception as exc:  # noqa: BLE001
            self._show_error(str(exc))
            return
        self._show_result(
            geom,
            overlay_base=self._base,
            extra="Drag red (thickness) or orange (camber) control points to reshape the section.",
        )
        self._redraw_handles()

    def _redraw_handles(self) -> None:
        tx = self._x_ctrl[1:]
        t_up = self._camber_ctrl[1:] + 0.5 * self._thick_ctrl[1:]
        cx = self._x_ctrl[1:]
        cy = self._camber_ctrl[1:]
        self.preview.plot.addItem(
            pg.ScatterPlotItem(tx, t_up, symbol="o", size=9,
                               brush=pg.mkBrush("#d92d20"), pen=pg.mkPen("#ffffff"))
        )
        self.preview.plot.addItem(
            pg.ScatterPlotItem(cx, cy, symbol="o", size=9,
                               brush=pg.mkBrush("#f79009"), pen=pg.mkPen("#ffffff"))
        )


# --------------------------------------------------------------------------- #
# Management > Preview selected airfoil (large inspection window + coordinate table)
# --------------------------------------------------------------------------- #
class PreviewDialog(QDialog):
    def __init__(self, parent, summary: db.AirfoilSummary, geom: NormalizedAirfoil) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Preview selected airfoil — {summary.name}")
        self.resize(1240, 840)

        root = QVBoxLayout(self)
        title = QLabel(summary.name, self)
        _bold(title, 5)
        root.addWidget(title)
        if summary.note:
            note = QLabel(summary.note, self)
            note.setStyleSheet("color: #667085;")
            note.setWordWrap(True)
            root.addWidget(note)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        left = QWidget(splitter)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 6, 0)
        self.plot = AirfoilPlot(left, min_height=420)
        self.plot.show_airfoil(geom)
        left_layout.addWidget(self.plot, 1)
        t_text, c_text = _metric_readout(geom)
        left_layout.addWidget(QLabel(t_text, left))
        left_layout.addWidget(QLabel(c_text, left))
        left_layout.addWidget(
            QLabel(
                f"Trailing-edge gap {geom.te_gap_pct:.3f}% of chord   |   "
                f"{geom.selig.shape[0]} Selig points (unit chord)",
                left,
            )
        )

        right = QWidget(splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.addWidget(QLabel(f"Coordinates ({geom.selig.shape[0]} points):", right))
        table = QTableWidget(geom.selig.shape[0], 4, right)
        table.setHorizontalHeaderLabels(["#", "x / c", "y / c", "Surface"])
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        n_side = (geom.selig.shape[0] - 1) // 2
        for i, (x, y) in enumerate(geom.selig):
            if i < n_side:
                surface = "Upper"
            elif i == n_side:
                surface = "Leading edge"
            else:
                surface = "Lower"
            for col, value in enumerate((str(i), f"{x:.7f}", f"{y:.7f}", surface)):
                table.setItem(i, col, QTableWidgetItem(value))
        right_layout.addWidget(table, 1)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([720, 480])
        root.addWidget(splitter, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        root.addWidget(buttons)


# --------------------------------------------------------------------------- #
# Management > Airfoils comparing... (multi-airfoil overlay + comparison table)
# --------------------------------------------------------------------------- #
class CompareDialog(QDialog):
    def __init__(
        self,
        parent,
        summaries: list[db.AirfoilSummary],
        coord_loader: Callable[[int], np.ndarray],
        initial_id: int | None = None,
    ) -> None:
        super().__init__(parent)
        self._summaries = summaries
        self._by_id = {s.id: s for s in summaries}
        self._coord_loader = coord_loader
        self.setWindowTitle("Airfoils comparing…")
        self.resize(1280, 820)

        root = QVBoxLayout(self)
        title = QLabel("Airfoils comparing…", self)
        _bold(title, 4)
        root.addWidget(title)
        hint = QLabel("Select two or more airfoils on the left (Ctrl/Shift + click) to overlay and compare them.", self)
        hint.setStyleSheet("color: #667085;")
        root.addWidget(hint)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        left = QWidget(splitter)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 6, 0)
        self.filter_edit = QLineEdit(left)
        self.filter_edit.setPlaceholderText("Filter list…")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._filter_list)
        left_layout.addWidget(self.filter_edit)
        self.list_widget = QListWidget(left)
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_widget.setAlternatingRowColors(True)
        for summary in summaries:
            item = QListWidgetItem(summary.name)
            item.setData(Qt.ItemDataRole.UserRole, summary.id)
            self.list_widget.addItem(item)
            if summary.id == initial_id:
                item.setSelected(True)
                self.list_widget.setCurrentItem(item)
        self.list_widget.itemSelectionChanged.connect(self._update_comparison)
        left_layout.addWidget(self.list_widget, 1)

        right = QWidget(splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 0, 0, 0)
        self.plot = AirfoilPlot(right, min_height=300)
        right_layout.addWidget(self.plot, 3)
        self.table = QTableWidget(0, 7, right)
        self.table.setHorizontalHeaderLabels(
            ["Name", "Max thickness %", "at x/c %", "Max camber %", "at x/c %", "TE gap %", "Note"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        right_layout.addWidget(self.table, 2)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([340, 900])
        root.addWidget(splitter, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        root.addWidget(buttons)

        self._geom_cache: dict[int, NormalizedAirfoil] = {}
        self._update_comparison()

    def _filter_list(self, text: str) -> None:
        q = text.strip().lower()
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            item.setHidden(bool(q) and q not in item.text().lower())

    def _selected_ids(self) -> list[int]:
        rows = sorted(self.list_widget.row(item) for item in self.list_widget.selectedItems())
        ids = []
        for row in rows[:10]:
            item = self.list_widget.item(row)
            ids.append(int(item.data(Qt.ItemDataRole.UserRole)))
        return ids

    def _geom_for(self, airfoil_id: int) -> NormalizedAirfoil:
        if airfoil_id not in self._geom_cache:
            coords = self._coord_loader(airfoil_id)
            self._geom_cache[airfoil_id] = normalized_from_selig(coords)
        return self._geom_cache[airfoil_id]

    def _update_comparison(self, *_args) -> None:
        ids = self._selected_ids()
        items = []
        self.table.setRowCount(len(ids))
        for i, airfoil_id in enumerate(ids):
            summary = self._by_id[airfoil_id]
            try:
                geom = self._geom_for(airfoil_id)
            except Exception:  # noqa: BLE001
                continue
            color = COMPARE_COLORS[i % len(COMPARE_COLORS)]
            items.append((geom, color, summary.name))
            values = [
                summary.name,
                f"{geom.max_thickness_pct:.2f}",
                f"{geom.max_thickness_x_pct:.1f}",
                f"{geom.max_camber_pct:.2f}",
                f"{geom.max_camber_x_pct:.1f}",
                f"{geom.te_gap_pct:.3f}",
                summary.note or "",
            ]
            for col, value in enumerate(values):
                cell = QTableWidgetItem(value)
                if col == 0:
                    cell.setForeground(QBrush(QColor(color)))
                self.table.setItem(i, col, cell)
        self.plot.show_many(items, show_fill=False)


# --------------------------------------------------------------------------- #
# Blending / mixing dialog (all six Process blending tools)
# --------------------------------------------------------------------------- #
class BlendDialog(PreviewSaveDialog):
    """Generic live-preview blending dialog for A/B airfoil combinations."""

    MODES = {
        "linear": "Generate a mix of two airfoils",
        "parts": "Generate a new airfoil using upper/lower parts of different ones",
        "thickness_camber": "Generate a new airfoil using thickness distribution and camber line of different airfoils",
        "front_rear": "Generate a mix of two airfoils using different FRONT-REAR mix values",
        "upper_lower_mix": "Generate a new airfoil using UPPER/LOWER parts as a MIX of different ones",
        "shape_camber_mix": "Generate a new airfoil using external SHAPE and CAMBER line as a MIX of different ones",
    }

    def __init__(
        self,
        parent,
        mode: str,
        summaries: list[db.AirfoilSummary],
        geom_loader: Callable[[int], NormalizedAirfoil],
        default_a_id: int | None,
        existing_names: set[str],
    ) -> None:
        if mode not in self.MODES:
            raise ValueError(f"unknown blend mode: {mode!r}")
        self.mode = mode
        self._summaries = sorted(summaries, key=lambda s: (s.name.lower(), s.id))
        self._by_id = {s.id: s for s in self._summaries}
        self._geom_loader = geom_loader
        self._geom_cache: dict[int, NormalizedAirfoil] = {}
        self._auto_name = True
        self.title_text = self.MODES[mode]

        # Default A = selected airfoil, B = next airfoil in alphabetical order.
        default_a = default_a_id if default_a_id in self._by_id else self._summaries[0].id
        ids = [s.id for s in self._summaries]
        idx = ids.index(default_a)
        default_b = ids[(idx + 1) % len(ids)] if len(ids) > 1 else default_a

        default_name, default_note = self._default_name_note(self._by_id[default_a].name, self._by_id[default_b].name)
        super().__init__(
            parent,
            title=self.title_text,
            subtitle="Choose Airfoil A and Airfoil B and adjust the blend controls; the blue outline is the live result.",
            existing_names=existing_names,
            default_name=default_name,
            default_note=default_note,
            resize=(1080, 740),
        )
        self._default_a_id = default_a
        self._default_b_id = default_b
        self.a_combo.setCurrentIndex(self.a_combo.findData(default_a))
        self.b_combo.setCurrentIndex(self.b_combo.findData(default_b))
        self._auto_name = True
        self.name_edit.textEdited.connect(lambda *_: setattr(self, "_auto_name", False))
        self._on_ab_changed()

    @staticmethod
    def _default_name_note(a_name: str, b_name: str) -> tuple[str, str]:
        return f"{a_name} + {b_name} mix", f"Blend of {a_name} and {b_name}"

    def _populate_combo(self, combo: QComboBox) -> None:
        for summary in self._summaries:
            combo.addItem(summary.name, summary.id)

    def _build_controls(self, layout: QVBoxLayout) -> None:
        ab_box = QGroupBox("Source airfoils", self)
        ab_form = QFormLayout(ab_box)
        self.a_combo = QComboBox(self)
        self.b_combo = QComboBox(self)
        self._populate_combo(self.a_combo)
        self._populate_combo(self.b_combo)
        self.a_combo.currentIndexChanged.connect(self._on_ab_changed)
        self.b_combo.currentIndexChanged.connect(self._on_ab_changed)
        ab_form.addRow("Airfoil A:", self.a_combo)
        ab_form.addRow("Airfoil B:", self.b_combo)
        layout.addWidget(ab_box)

        mix_box = QGroupBox("Mix controls", self)
        self.mix_form = QFormLayout(mix_box)
        self._sliders: dict[str, tuple[QSlider, QDoubleSpinBox]] = {}
        self._choice_combos: dict[str, QComboBox] = {}

        if self.mode == "linear":
            self._add_slider_row("mix", "Mix A → B:", 50.0)
        elif self.mode == "parts":
            self._add_choice_row("upper_from", "Upper surface from:", ["Airfoil A", "Airfoil B"], 0)
            self._add_choice_row("lower_from", "Lower surface from:", ["Airfoil A", "Airfoil B"], 1)
        elif self.mode == "thickness_camber":
            self._add_choice_row("thickness_from", "Thickness distribution from:", ["Airfoil A", "Airfoil B"], 0)
            self._add_choice_row("camber_from", "Camber line from:", ["Airfoil A", "Airfoil B"], 1)
        elif self.mode == "front_rear":
            self._add_slider_row("front", "Front (LE) mix A→B:", 0.0)
            self._add_slider_row("rear", "Rear (TE) mix A→B:", 100.0)
        elif self.mode == "upper_lower_mix":
            self._add_slider_row("upper_mix", "Upper surface mix A→B:", 50.0)
            self._add_slider_row("lower_mix", "Lower surface mix A→B:", 50.0)
        elif self.mode == "shape_camber_mix":
            self._add_slider_row("thickness_mix", "Thickness distribution mix A→B:", 50.0)
            self._add_slider_row("camber_mix", "Camber line mix A→B:", 50.0)

        layout.addWidget(mix_box)
        hint = QLabel(self._mode_hint(), self)
        hint.setStyleSheet("color: #667085;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

    def _mode_hint(self) -> str:
        return {
            "linear": "0 % = pure Airfoil A, 100 % = pure Airfoil B.",
            "parts": "Combines the complete upper surface of one airfoil with the complete lower surface of the other.",
            "thickness_camber": "Keeps the thickness envelope of one airfoil and applies the mean camber line of the other.",
            "front_rear": "Blend ratio changes smoothly from the leading edge (front) to the trailing edge (rear).",
            "upper_lower_mix": "Upper and lower surfaces are blended independently between A and B.",
            "shape_camber_mix": "Thickness distribution and camber line are blended independently between A and B.",
        }[self.mode]

    def _add_slider_row(self, key: str, label: str, default: float) -> None:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(int(round(default)))
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 100.0)
        spin.setDecimals(0)
        spin.setSingleStep(1.0)
        spin.setSuffix(" %")
        spin.setValue(default)
        slider.valueChanged.connect(lambda v: spin.setValue(float(v)))
        spin.valueChanged.connect(lambda v: slider.setValue(int(round(v))))
        spin.valueChanged.connect(self._update)
        row = QHBoxLayout()
        row.addWidget(slider, 1)
        row.addWidget(spin)
        self.mix_form.addRow(label, row)
        self._sliders[key] = (slider, spin)

    def _add_choice_row(self, key: str, label: str, options: list[str], default_index: int) -> None:
        combo = QComboBox(self)
        combo.addItems(options)
        combo.setCurrentIndex(default_index)
        combo.currentIndexChanged.connect(self._update)
        self.mix_form.addRow(label, combo)
        self._choice_combos[key] = combo

    def _slider_value(self, key: str) -> float:
        return float(self._sliders[key][1].value())

    def _choice_a(self, key: str) -> bool:
        return self._choice_combos[key].currentIndex() == 0

    def _geom_for_id(self, airfoil_id: int) -> NormalizedAirfoil:
        if airfoil_id not in self._geom_cache:
            self._geom_cache[airfoil_id] = self._geom_loader(airfoil_id)
        return self._geom_cache[airfoil_id]

    def _on_ab_changed(self, *_args) -> None:
        self._a_id = int(self.a_combo.currentData())
        self._b_id = int(self.b_combo.currentData())
        self._geom_a = self._geom_for_id(self._a_id)
        self._geom_b = self._geom_for_id(self._b_id)
        if self._auto_name:
            base_name, _ = self._default_name_note(self._by_id[self._a_id].name, self._by_id[self._b_id].name)
            self.name_edit.setText(_unique_name(base_name, self._existing_lower))
        self._update()

    def _compute(self) -> NormalizedAirfoil:
        a, b = self._geom_a, self._geom_b
        if self.mode == "linear":
            return blend_airfoils(a, b, self._slider_value("mix") / 100.0)
        if self.mode == "parts":
            upper = a if self._choice_a("upper_from") else b
            lower = a if self._choice_a("lower_from") else b
            return combine_upper_lower(upper, lower)
        if self.mode == "thickness_camber":
            thickness = a if self._choice_a("thickness_from") else b
            camber = a if self._choice_a("camber_from") else b
            return combine_thickness_camber(thickness, camber)
        if self.mode == "front_rear":
            return blend_front_rear(a, b, self._slider_value("front"), self._slider_value("rear"))
        if self.mode == "upper_lower_mix":
            return blend_upper_lower(a, b, self._slider_value("upper_mix"), self._slider_value("lower_mix"))
        if self.mode == "shape_camber_mix":
            return blend_shape_camber(a, b, self._slider_value("thickness_mix"), self._slider_value("camber_mix"))
        raise ValueError(self.mode)

    def _update(self, *_args) -> None:
        if not hasattr(self, "_geom_a"):
            return
        try:
            geom = self._compute()
        except Exception as exc:  # noqa: BLE001
            self._show_error(str(exc))
            return
        summary_a = self._by_id[self._a_id]
        summary_b = self._by_id[self._b_id]
        self._show_result(
            geom,
            overlay_base=self._geom_a,
            extra=f"Grey dashed = Airfoil A ({summary_a.name}); blue = blended result from A ({summary_a.name}) and B ({summary_b.name}).",
        )


# --------------------------------------------------------------------------- #
# Process > XFoil airfoil processing tools
# --------------------------------------------------------------------------- #
class RepanelDialog(PreviewSaveDialog):
    def __init__(self, parent, summary, base_geom: NormalizedAirfoil, existing_names: set[str]) -> None:
        self._base = base_geom
        super().__init__(
            parent,
            title=f"Repanel / cosine-distribute nodes — {summary.name}",
            subtitle="Redistribute panel nodes with cosine spacing (PCHIP interpolation, TE/LE pinned).",
            existing_names=existing_names,
            default_name=f"{summary.name} (repanel)",
            default_note=f"Cosine-repanelled from {summary.name}",
        )
        self._update()

    def _build_controls(self, layout: QVBoxLayout) -> None:
        box = QGroupBox("Panelling", self)
        form = QFormLayout(box)
        self.nodes_spin = QSpinBox(self)
        self.nodes_spin.setRange(20, 250)
        self.nodes_spin.setValue(100)
        self.nodes_spin.setSuffix(" per side")
        self.nodes_spin.setToolTip("Output Selig polyline has 2 × nodes + 1 points")
        form.addRow("Cosine intervals:", self.nodes_spin)
        self.points_label = QLabel("", self)
        form.addRow(self.points_label)
        layout.addWidget(box)
        self.nodes_spin.valueChanged.connect(self._update)

    def _update(self, *_args) -> None:
        n = int(self.nodes_spin.value())
        self.points_label.setText(f"→ {(2 * n + 1)} Selig points")
        try:
            geom = repanel_airfoil(self._base, n_side=n)
        except Exception as exc:  # noqa: BLE001
            self._show_error(str(exc))
            return
        self._show_result(geom, overlay_base=self._base, extra=f"Cosine-spaced: {geom.selig.shape[0]} points.")


class TrailingEdgeDialog(PreviewSaveDialog):
    def __init__(self, parent, summary, base_geom: NormalizedAirfoil, existing_names: set[str]) -> None:
        self._base = base_geom
        super().__init__(
            parent,
            title=f"Set trailing edge gap — {summary.name}",
            subtitle="Open or close the trailing edge by moving both surfaces symmetrically from LE to TE (camber midpoint stays fixed).",
            existing_names=existing_names,
            default_name=f"{summary.name} (TE gap)",
            default_note=f"Trailing-edge gap adjusted from {summary.name}",
        )
        self._update()

    def _build_controls(self, layout: QVBoxLayout) -> None:
        box = QGroupBox("Trailing edge", self)
        form = QFormLayout(box)
        self.gap_spin = QDoubleSpinBox(self)
        self.gap_spin.setRange(0.0, 25.0)
        self.gap_spin.setDecimals(2)
        self.gap_spin.setSingleStep(0.05)
        self.gap_spin.setSuffix(" % of chord")
        self.gap_spin.setValue(min(max(self._base.te_gap_pct, 0.0), 25.0))
        self.gap_spin.valueChanged.connect(self._update)
        form.addRow("Target TE gap/thickness:", self.gap_spin)
        layout.addWidget(box)
        info = QLabel(f"Current TE gap: {self._base.te_gap_pct:.3f}% of chord. Set 0 for a sharp closed trailing edge.", self)
        info.setWordWrap(True)
        info.setStyleSheet("color: #667085;")
        layout.addWidget(info)

    def _update(self, *_args) -> None:
        try:
            geom = modify_airfoil(self._base, te_gap_pct=float(self.gap_spin.value()))
        except Exception as exc:  # noqa: BLE001
            self._show_error(str(exc))
            return
        self._show_result(
            geom,
            overlay_base=self._base,
            extra=f"TE gap {self._base.te_gap_pct:.3f}% → {geom.te_gap_pct:.3f}% of chord.",
        )


class SmoothDistributionDialog(PreviewSaveDialog):
    def __init__(self, parent, summary, base_geom: NormalizedAirfoil, existing_names: set[str]) -> None:
        self._base = base_geom
        super().__init__(
            parent,
            title=f"Smooth panel distribution — {summary.name}",
            subtitle="Apply a light 3-point panel-distribution smoothing (pinned LE/TE).",
            existing_names=existing_names,
            default_name=f"{summary.name} (smoothed)",
            default_note=f"Panel distribution smoothed from {summary.name}",
        )
        self._update()

    def _build_controls(self, layout: QVBoxLayout) -> None:
        box = QGroupBox("Smoothing", self)
        form = QFormLayout(box)
        self.passes_spin = QSpinBox(self)
        self.passes_spin.setRange(1, 10)
        self.passes_spin.setValue(1)
        self.passes_spin.setSuffix(" passes")
        self.strength_spin = QDoubleSpinBox(self)
        self.strength_spin.setRange(0.1, 1.0)
        self.strength_spin.setDecimals(2)
        self.strength_spin.setSingleStep(0.05)
        self.strength_spin.setValue(0.50)
        form.addRow("Passes:", self.passes_spin)
        form.addRow("Strength:", self.strength_spin)
        layout.addWidget(box)
        self.passes_spin.valueChanged.connect(self._update)
        self.strength_spin.valueChanged.connect(self._update)

    def _update(self, *_args) -> None:
        try:
            geom = smooth_panel_distribution(
                self._base,
                strength=float(self.strength_spin.value()),
                passes=int(self.passes_spin.value()),
            )
        except Exception as exc:  # noqa: BLE001
            self._show_error(str(exc))
            return
        self._show_result(geom, overlay_base=self._base, extra="Panel nodes smoothed; endpoints pinned.")


# --------------------------------------------------------------------------- #
# Process > Check-decrease roughness of selected airfoil
# --------------------------------------------------------------------------- #
class RoughnessDialog(PreviewSaveDialog):
    def __init__(self, parent, summary, base_geom: NormalizedAirfoil, existing_names: set[str]) -> None:
        self._base = base_geom
        self._before = roughness_report(base_geom)
        super().__init__(
            parent,
            title=f"Check-decrease roughness — {summary.name}",
            subtitle="Curvature / second-derivative roughness spikes along the upper and lower surfaces, with Savitzky-Golay or spline smoothing.",
            existing_names=existing_names,
            default_name=f"{summary.name} (smoothed)",
            default_note=f"Roughness reduced with smoothing from {summary.name}",
            resize=(1120, 800),
        )
        self.rough_plot = pg.PlotWidget(background="w")
        self.rough_plot.setMinimumHeight(170)
        self.rough_plot.setLabel("bottom", "x / c")
        self.rough_plot.setLabel("left", "Roughness |Δ²y|")
        self.rough_plot.showGrid(x=True, y=True, alpha=0.18)
        self.rough_plot.hideButtons()
        self.rough_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.rough_plot.getAxis("left").enableAutoSIPrefix(False)
        self._left_layout.insertWidget(1, self.rough_plot, 0)
        self._update()

    def _build_controls(self, layout: QVBoxLayout) -> None:
        box = QGroupBox("Smoothing method", self)
        form = QFormLayout(box)
        self.method_combo = QComboBox(self)
        self.method_combo.addItem("Savitzky-Golay filter", "savgol")
        self.method_combo.addItem("Spline smoothing", "spline")
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        form.addRow("Method:", self.method_combo)
        self.window_spin = QSpinBox(self)
        self.window_spin.setRange(5, 51)
        self.window_spin.setSingleStep(2)
        self.window_spin.setValue(11)
        self.window_spin.setSuffix(" points")
        self.polyorder_spin = QSpinBox(self)
        self.polyorder_spin.setRange(2, 5)
        self.polyorder_spin.setValue(3)
        self.passes_spin = QSpinBox(self)
        self.passes_spin.setRange(1, 5)
        self.passes_spin.setValue(1)
        self.passes_spin.setSuffix(" passes")
        self.spline_spin = QDoubleSpinBox(self)
        self.spline_spin.setRange(0.0, 0.01)
        self.spline_spin.setDecimals(5)
        self.spline_spin.setSingleStep(0.00005)
        self.spline_spin.setValue(0.00005)
        self.window_label = QLabel("Window:", self)
        self.polyorder_label = QLabel("Polyorder:", self)
        self.passes_label = QLabel("Passes:", self)
        form.addRow(self.window_label, self.window_spin)
        form.addRow(self.polyorder_label, self.polyorder_spin)
        form.addRow(self.passes_label, self.passes_spin)
        self.spline_label = QLabel("Smoothing factor s:", self)
        form.addRow(self.spline_label, self.spline_spin)
        layout.addWidget(box)
        for w in (self.window_spin, self.polyorder_spin, self.passes_spin, self.spline_spin):
            w.valueChanged.connect(self._update)
        self.score_label = QLabel("", self)
        self.score_label.setWordWrap(True)
        layout.addWidget(self.score_label)
        self._on_method_changed()

    def _on_method_changed(self, *_args) -> None:
        is_savgol = self.method_combo.currentData() == "savgol"
        for w in (self.window_label, self.window_spin, self.polyorder_label, self.polyorder_spin, self.passes_label, self.passes_spin):
            w.setVisible(is_savgol)
        self.spline_label.setVisible(not is_savgol)
        self.spline_spin.setVisible(not is_savgol)
        self._update()

    def _update(self, *_args) -> None:
        method = self.method_combo.currentData()
        try:
            geom = smooth_airfoil(
                self._base,
                method=method,
                window=int(self.window_spin.value()),
                polyorder=int(self.polyorder_spin.value()),
                passes=int(self.passes_spin.value()),
                smoothing=float(self.spline_spin.value()),
            )
        except Exception as exc:  # noqa: BLE001
            self._show_error(str(exc))
            return
        after = roughness_report(geom)
        before = self._before
        extra = (
            f"Roughness score (2nd-difference RMS): {before.total_roughness:.6f} → {after.total_roughness:.6f}  "
            f"(Δ {after.total_roughness - before.total_roughness:+.6f})   |   "
            f"Spikes: upper {len(before.upper_spikes)} → {len(after.upper_spikes)}, "
            f"lower {len(before.lower_spikes)} → {len(after.lower_spikes)}"
        )
        self._show_result(geom, overlay_base=self._base, extra=extra)
        self.score_label.setText(extra.split("   |   ")[0])
        if not hasattr(self, "rough_plot"):
            return

        # Second-derivative roughness |Δ²y| plot: before (solid + spike markers) vs smoothed (dashed).
        pw = self.rough_plot
        pw.clear()
        x = before.roughness_x
        u_before = pw.plot(x, before.upper_roughness_curve, pen=pg.mkPen("#d92d20", width=1.6))
        l_before = pw.plot(x, before.lower_roughness_curve, pen=pg.mkPen("#1d4ed8", width=1.6))
        u_after = pw.plot(x, after.upper_roughness_curve, pen=pg.mkPen("#d92d20", width=1.3, style=Qt.PenStyle.DashLine))
        pw.plot(x, after.lower_roughness_curve, pen=pg.mkPen("#1d4ed8", width=1.3, style=Qt.PenStyle.DashLine))
        if before.upper_spikes.size:
            pw.addItem(pg.ScatterPlotItem(x[before.upper_spikes], before.upper_roughness_curve[before.upper_spikes], symbol="x", size=10, pen=pg.mkPen("#d92d20", width=2), brush=None))
        if before.lower_spikes.size:
            pw.addItem(pg.ScatterPlotItem(x[before.lower_spikes], before.lower_roughness_curve[before.lower_spikes], symbol="x", size=10, pen=pg.mkPen("#1d4ed8", width=2), brush=None))
        legend = pg.LegendItem(offset=(8, 8))
        legend.setParentItem(pw.getViewBox())
        legend.addItem(u_before, "Upper (before)")
        legend.addItem(l_before, "Lower (before)")
        legend.addItem(u_after, "Upper (smoothed)")
        pw.autoRange()
