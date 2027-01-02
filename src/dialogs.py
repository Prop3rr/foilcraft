"""Qt dialogs for the Airfoils management screen.

* :class:`FilterParametersDialog` – advanced parameter filter
* :class:`ImportDialog`            – preview + confirm an imported .dat/.cor file
* :class:`ProcessDialog`           – live overlay modification of an airfoil

All geometry / database logic lives in :mod:`src.geometry`, :mod:`src.db` and
:mod:`src.airfoil_io`; these classes only collect input and preview results.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src import db
from src.airfoil_io import ParsedAirfoilFile
from src.geometry import (
    SYMMETRIC_CAMBER_TOL_PCT,
    NormalizedAirfoil,
    modify_airfoil,
)
from src.plot_widget import AirfoilPlot


# --------------------------------------------------------------------------- #
# Parameter filter model + dialog
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ParameterFilter:
    """Advanced numeric filter over airfoil max thickness / max camber."""

    min_thickness_pct: float = 0.0
    max_thickness_pct: float = 100.0
    min_camber_pct: float = 0.0
    max_camber_pct: float = 100.0
    symmetric_only: bool = False

    @property
    def is_active(self) -> bool:
        """False when the filter lets every airfoil through."""
        return not (
            self.min_thickness_pct <= 0.0
            and self.max_thickness_pct >= 100.0
            and self.min_camber_pct <= 0.0
            and self.max_camber_pct >= 100.0
            and not self.symmetric_only
        )

    def matches(self, airfoil: db.AirfoilSummary) -> bool:
        if not (self.min_thickness_pct <= airfoil.max_thickness_pct <= self.max_thickness_pct):
            return False
        if not (self.min_camber_pct <= airfoil.max_camber_pct <= self.max_camber_pct):
            return False
        if self.symmetric_only and abs(airfoil.max_camber_pct) > SYMMETRIC_CAMBER_TOL_PCT:
            return False
        return True

    def describe(self) -> str:
        parts = [
            f"thickness {self.min_thickness_pct:.2f}–{self.max_thickness_pct:.2f}%",
            f"camber {self.min_camber_pct:.2f}–{self.max_camber_pct:.2f}%",
        ]
        if self.symmetric_only:
            parts.append("symmetric only")
        return ", ".join(parts)


class FilterParametersDialog(QDialog):
    """Dialog collecting Min/Max thickness, Min/Max camber and symmetric-only."""

    def __init__(self, parent: QWidget | None = None, current: ParameterFilter | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Filter by parameters")
        self.setMinimumWidth(420)
        cur = current or ParameterFilter()

        root = QVBoxLayout(self)
        intro = QLabel(
            "Show only airfoils whose pre-computed maximum thickness and maximum "
            "camber (% of chord) fall within these limits.",
            self,
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        box = QGroupBox("Parameter limits", self)
        form = QFormLayout(box)

        self.min_thickness_spin = self._make_spin(cur.min_thickness_pct)
        self.max_thickness_spin = self._make_spin(cur.max_thickness_pct)
        self.min_camber_spin = self._make_spin(cur.min_camber_pct)
        self.max_camber_spin = self._make_spin(cur.max_camber_pct)

        form.addRow("Min thickness (% chord):", self.min_thickness_spin)
        form.addRow("Max thickness (% chord):", self.max_thickness_spin)
        form.addRow("Min camber (% chord):", self.min_camber_spin)
        form.addRow("Max camber (% chord):", self.max_camber_spin)

        self.symmetric_check = QCheckBox(
            f"Symmetric only (|max camber| ≤ {SYMMETRIC_CAMBER_TOL_PCT:g}% of chord)", self
        )
        self.symmetric_check.setChecked(cur.symmetric_only)
        form.addRow(self.symmetric_check)
        root.addWidget(box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Apply filter")
        reset_btn = buttons.addButton("Reset to defaults", QDialogButtonBox.ButtonRole.ResetRole)
        reset_btn.clicked.connect(self._reset)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    @staticmethod
    def _make_spin(value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 100.0)
        spin.setDecimals(2)
        spin.setSingleStep(0.5)
        spin.setSuffix(" %")
        spin.setValue(float(value))
        return spin

    def _reset(self) -> None:
        defaults = ParameterFilter()
        self.min_thickness_spin.setValue(defaults.min_thickness_pct)
        self.max_thickness_spin.setValue(defaults.max_thickness_pct)
        self.min_camber_spin.setValue(defaults.min_camber_pct)
        self.max_camber_spin.setValue(defaults.max_camber_pct)
        self.symmetric_check.setChecked(defaults.symmetric_only)

    def accept(self) -> None:  # noqa: D401
        if self.min_thickness_spin.value() > self.max_thickness_spin.value():
            QMessageBox.warning(
                self, "Invalid limits", "Min thickness must not exceed Max thickness."
            )
            return
        if self.min_camber_spin.value() > self.max_camber_spin.value():
            QMessageBox.warning(
                self, "Invalid limits", "Min camber must not exceed Max camber."
            )
            return
        super().accept()

    def values(self) -> ParameterFilter:
        return ParameterFilter(
            min_thickness_pct=float(self.min_thickness_spin.value()),
            max_thickness_pct=float(self.max_thickness_spin.value()),
            min_camber_pct=float(self.min_camber_spin.value()),
            max_camber_pct=float(self.max_camber_spin.value()),
            symmetric_only=bool(self.symmetric_check.isChecked()),
        )


# --------------------------------------------------------------------------- #
# Shared dialog helpers
# --------------------------------------------------------------------------- #
def _metric_readout(geom: NormalizedAirfoil) -> tuple[str, str]:
    thickness = (
        f"Max thickness {geom.max_thickness_pct:.2f}% at "
        f"{geom.max_thickness_x_pct:.1f}% of the chord"
    )
    camber = (
        f"Max camber {geom.max_camber_pct:.2f}% at "
        f"{geom.max_camber_x_pct:.1f}% of the chord"
    )
    return thickness, camber


def _bold(label: QLabel, delta: int = 2) -> None:
    font = QFont(label.font())
    font.setPointSize(font.pointSize() + delta)
    font.setBold(True)
    label.setFont(font)


def _unique_name(base: str, existing_lower: set[str]) -> str:
    base = base.strip()
    if base.lower() not in existing_lower:
        return base
    candidate = f"{base} (2)"
    n = 3
    while candidate.lower() in existing_lower:
        candidate = f"{base} ({n})"
        n += 1
    return candidate


# --------------------------------------------------------------------------- #
# Import preview dialog
# --------------------------------------------------------------------------- #
class ImportDialog(QDialog):
    """Preview a parsed .dat/.cor file, edit name/note, then add to the DB."""

    def __init__(
        self,
        parent: QWidget | None,
        file_path: Path,
        parsed: ParsedAirfoilFile,
        geom: NormalizedAirfoil,
        existing_names: set[str],
        default_note: str = "",
        info_override: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._existing_lower = {n.lower() for n in existing_names}
        self._geom = geom
        self.setWindowTitle("Import airfoil coordinates")
        self.resize(880, 640)

        root = QVBoxLayout(self)
        title = QLabel("Import preview", self)
        _bold(title, 4)
        root.addWidget(title)

        if info_override:
            info = QLabel(info_override, self)
        else:
            info = QLabel(
                f"<b>File:</b> {file_path.name} &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"<b>Detected format:</b> {parsed.format.capitalize()} &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"<b>Raw points:</b> {parsed.n_points}",
                self,
            )
        root.addWidget(info)

        fields = QGridLayout()
        fields.addWidget(QLabel("Airfoil name:", self), 0, 0)
        self.name_edit = QLineEdit(parsed.name, self)
        fields.addWidget(self.name_edit, 0, 1)
        fields.addWidget(QLabel("Note (optional):", self), 1, 0)
        self.note_edit = QLineEdit(default_note, self)
        fields.addWidget(self.note_edit, 1, 1)
        fields.setColumnStretch(1, 1)
        root.addLayout(fields)

        self.preview = AirfoilPlot(self, min_height=300)
        self.preview.show_airfoil(geom)
        root.addWidget(self.preview, 1)

        t_text, c_text = _metric_readout(geom)
        self.thickness_label = QLabel(t_text, self)
        self.camber_label = QLabel(c_text, self)
        self.te_label = QLabel(
            f"Trailing-edge gap {geom.te_gap_pct:.3f}% of chord   |   "
            f"normalised to {geom.selig.shape[0]} Selig points (unit chord)",
            self,
        )
        self.te_label.setStyleSheet("color: #667085;")
        root.addWidget(self.thickness_label)
        root.addWidget(self.camber_label)
        root.addWidget(self.te_label)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Add to database")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def accept(self) -> None:  # noqa: D401
        name = " ".join(self.name_edit.text().split())
        if not name:
            QMessageBox.warning(self, "Name required", "Please enter an airfoil name.")
            return
        if name.lower() in self._existing_lower:
            QMessageBox.warning(
                self,
                "Duplicate name",
                f"An airfoil named {name!r} already exists. Choose another name.",
            )
            return
        super().accept()

    def values(self) -> tuple[str, str]:
        name = " ".join(self.name_edit.text().split())
        note = " ".join(self.note_edit.text().split())
        return name, note

    @property
    def geometry(self) -> NormalizedAirfoil:
        return self._geom


# --------------------------------------------------------------------------- #
# F2 quick edit dialog (name + note in one place)
# --------------------------------------------------------------------------- #
class QuickEditDialog(QDialog):
    """Edit an airfoil's name and note together (F2 quick edit)."""

    def __init__(
        self,
        parent: QWidget | None,
        name: str,
        note: str | None,
        existing_names: set[str],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Quick edit airfoil")
        self.setMinimumWidth(500)
        self._original_name = name
        self._existing_lower = {n.lower() for n in existing_names}
        self._existing_lower.discard(name.lower())

        root = QVBoxLayout(self)
        title = QLabel("Edit airfoil name and note", self)
        _bold(title, 3)
        root.addWidget(title)

        form = QFormLayout()
        self.name_edit = QLineEdit(name, self)
        self.name_edit.setPlaceholderText("Airfoil name")
        self.note_edit = QPlainTextEdit(self)
        self.note_edit.setPlainText(note or "")
        self.note_edit.setPlaceholderText("Optional note (can span multiple lines)")
        self.note_edit.setMinimumHeight(130)
        form.addRow("Airfoil name:", self.name_edit)
        form.addRow("Note:", self.note_edit)
        root.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Save")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def accept(self) -> None:  # noqa: D401
        name = " ".join(self.name_edit.text().split())
        if not name:
            QMessageBox.warning(self, "Name required", "Please enter an airfoil name.")
            return
        if name.lower() in self._existing_lower:
            QMessageBox.warning(
                self,
                "Duplicate name",
                f"An airfoil named {name!r} already exists. Choose another name.",
            )
            return
        super().accept()

    def values(self) -> tuple[str, str]:
        name = " ".join(self.name_edit.text().split())
        note = self.note_edit.toPlainText().strip()
        return name, note


# --------------------------------------------------------------------------- #
# Process (modify airfoil) dialog with live overlay preview
# --------------------------------------------------------------------------- #
class ProcessDialog(QDialog):
    """Scale thickness/camber, adjust the TE gap and smooth with live preview."""

    def __init__(
        self,
        parent: QWidget | None,
        base_summary: db.AirfoilSummary,
        base_geom: NormalizedAirfoil,
        existing_names: set[str],
    ) -> None:
        super().__init__(parent)
        self._summary = base_summary
        self._base_geom = base_geom
        self._existing_lower = {n.lower() for n in existing_names}
        self._modified: NormalizedAirfoil = base_geom

        self.setWindowTitle(f"Modify airfoil — {base_summary.name}")
        self.resize(1040, 660)

        root = QVBoxLayout(self)
        title = QLabel(f"Modify airfoil: {base_summary.name}", self)
        _bold(title, 4)
        root.addWidget(title)
        subtitle = QLabel(
            "Grey dashed = original · blue = modified. Changes are saved as a new "
            "user airfoil; the original stays untouched.",
            self,
        )
        subtitle.setStyleSheet("color: #667085;")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        body = QHBoxLayout()
        body.setSpacing(12)

        # ---------------- Left: live overlay preview ----------------
        left = QVBoxLayout()
        self.preview = AirfoilPlot(self, min_height=380)
        left.addWidget(self.preview, 1)
        self.thickness_label = QLabel("", self)
        self.camber_label = QLabel("", self)
        self.delta_label = QLabel("", self)
        self.delta_label.setStyleSheet("color: #667085;")
        left.addWidget(self.thickness_label)
        left.addWidget(self.camber_label)
        left.addWidget(self.delta_label)
        body.addLayout(left, 3)

        # ---------------- Right: controls ----------------
        controls = QVBoxLayout()
        controls.setSpacing(10)

        dim_box = QGroupBox("Dimensions", self)
        dim_grid = QGridLayout(dim_box)
        dim_grid.setColumnStretch(1, 1)
        self.thickness_spin, self.thickness_slider = self._add_slider_row(
            dim_grid, 0, "Thickness scale:", 10.0, 300.0, 100.0, "%", 1.0
        )
        self.camber_spin, self.camber_slider = self._add_slider_row(
            dim_grid, 2, "Camber scale:", 0.0, 300.0, 100.0, "%", 1.0
        )
        controls.addWidget(dim_box)

        pos_box = QGroupBox("Peak positions (from leading edge)", self)
        pos_grid = QGridLayout(pos_box)
        pos_grid.setColumnStretch(1, 1)
        camber_pos_default = (
            base_geom.max_camber_x_pct if base_geom.max_camber_pct > 0.05 else 40.0
        )
        self.thickness_pos_slider, self.thickness_pos_readout = self._add_position_slider_row(
            pos_grid,
            0,
            "Max thickness position:",
            base_geom.max_thickness_x_pct,
            "Position of maximum thickness, as a percentage of the chord measured from "
            "the leading edge (1–99 %). Only the thickness distribution is shifted; "
            "the camber line stays unchanged.",
        )
        self.camber_pos_slider, self.camber_pos_readout = self._add_position_slider_row(
            pos_grid,
            1,
            "Max camber position:",
            camber_pos_default,
            "Position of maximum camber, as a percentage of the chord measured from the "
            "leading edge (1–99 %). Only the mean camber line is shifted; the thickness "
            "distribution stays unchanged. Symmetric sections (0 % camber) are unaffected.",
        )
        controls.addWidget(pos_box)

        te_box = QGroupBox("Trailing edge", self)
        te_form = QFormLayout(te_box)
        self.te_gap_spin = QDoubleSpinBox(self)
        self.te_gap_spin.setRange(0.0, 25.0)
        self.te_gap_spin.setDecimals(2)
        self.te_gap_spin.setSingleStep(0.05)
        self.te_gap_spin.setSuffix(" % of chord")
        self.te_gap_spin.setValue(min(max(base_geom.te_gap_pct, 0.0), 25.0))
        self.te_gap_spin.setToolTip(
            "Target trailing-edge gap in % of chord. Set to 0 for a sharp, closed trailing edge."
        )
        te_form.addRow("TE thickness:", self.te_gap_spin)
        controls.addWidget(te_box)

        smooth_box = QGroupBox("Smoothing", self)
        smooth_form = QFormLayout(smooth_box)
        self.smooth_passes_spin = QSpinBox(self)
        self.smooth_passes_spin.setRange(0, 20)
        self.smooth_passes_spin.setValue(0)
        self.smooth_passes_spin.setSuffix(" passes")
        self.smooth_passes_spin.setToolTip("0 = no smoothing")
        self.smooth_strength_spin = QDoubleSpinBox(self)
        self.smooth_strength_spin.setRange(0.05, 1.0)
        self.smooth_strength_spin.setDecimals(2)
        self.smooth_strength_spin.setSingleStep(0.05)
        self.smooth_strength_spin.setValue(0.50)
        smooth_form.addRow("Passes:", self.smooth_passes_spin)
        smooth_form.addRow("Strength:", self.smooth_strength_spin)
        controls.addWidget(smooth_box)

        save_box = QGroupBox("Save as new airfoil", self)
        save_form = QFormLayout(save_box)
        default_name = _unique_name(f"{base_summary.name} (modified)", self._existing_lower)
        self.name_edit = QLineEdit(default_name, self)
        self.note_edit = QLineEdit(f"Modified from {base_summary.name}", self)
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
        reset_btn = buttons.addButton("Reset changes", QDialogButtonBox.ButtonRole.ResetRole)
        reset_btn.clicked.connect(self._reset)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        # Live updates.
        self.thickness_spin.valueChanged.connect(lambda v: self.thickness_slider.setValue(int(round(v))))
        self.thickness_slider.valueChanged.connect(lambda v: self.thickness_spin.setValue(float(v)))
        self.camber_spin.valueChanged.connect(lambda v: self.camber_slider.setValue(int(round(v))))
        self.camber_slider.valueChanged.connect(lambda v: self.camber_spin.setValue(float(v)))
        for widget in (
            self.thickness_spin,
            self.camber_spin,
            self.te_gap_spin,
            self.smooth_passes_spin,
            self.smooth_strength_spin,
        ):
            widget.valueChanged.connect(self._update_preview)
        # Peak-position sliders recalculate the geometry and refresh the pyqtgraph
        # overlay immediately while dragging.
        self.thickness_pos_slider.valueChanged.connect(self._update_preview)
        self.camber_pos_slider.valueChanged.connect(self._update_preview)
        self._update_preview()

    @staticmethod
    def _add_position_slider_row(
        grid: QGridLayout,
        row: int,
        label: str,
        value: float,
        tooltip: str,
    ) -> tuple[QSlider, QLabel]:
        """Position slider in tenths of a % chord (range 1.0–99.0 %)."""
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(10, 990)
        slider.setSingleStep(5)
        slider.setPageStep(50)
        clamped = min(max(float(value), 1.0), 99.0)
        slider.setValue(int(round(clamped * 10.0)))
        slider.setToolTip(tooltip)
        readout = QLabel(f"{clamped:.1f} %", grid.parentWidget())
        readout.setMinimumWidth(64)
        readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(QLabel(label, grid.parentWidget()), row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(readout, row, 2)
        return slider, readout

    @staticmethod
    def _add_slider_row(
        grid: QGridLayout,
        row: int,
        label: str,
        minimum: float,
        maximum: float,
        value: float,
        suffix: str,
        step: float,
    ) -> tuple[QDoubleSpinBox, QSlider]:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(0)
        spin.setSingleStep(step)
        spin.setSuffix(f" {suffix}" if suffix else "")
        spin.setValue(value)
        spin.setMinimumWidth(96)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(int(minimum), int(maximum))
        slider.setValue(int(value))
        grid.addWidget(QLabel(label), row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(spin, row, 2)
        return spin, slider

    def _thickness_pos_pct(self) -> float:
        return float(self.thickness_pos_slider.value()) / 10.0

    def _camber_pos_pct(self) -> float:
        return float(self.camber_pos_slider.value()) / 10.0

    def _reset(self) -> None:
        self.thickness_spin.setValue(100.0)
        self.camber_spin.setValue(100.0)
        self.thickness_pos_slider.setValue(
            int(
                round(
                    min(max(float(self._base_geom.max_thickness_x_pct), 1.0), 99.0) * 10.0
                )
            )
        )
        camber_pos = (
            self._base_geom.max_camber_x_pct if self._base_geom.max_camber_pct > 0.05 else 40.0
        )
        self.camber_pos_slider.setValue(
            int(round(min(max(float(camber_pos), 1.0), 99.0) * 10.0))
        )
        self.te_gap_spin.setValue(min(max(self._base_geom.te_gap_pct, 0.0), 25.0))
        self.smooth_passes_spin.setValue(0)
        self.smooth_strength_spin.setValue(0.50)

    def _update_preview(self, *_args) -> None:
        thickness_pos = self._thickness_pos_pct()
        camber_pos = self._camber_pos_pct()
        self.thickness_pos_readout.setText(f"{thickness_pos:.1f} %")
        self.camber_pos_readout.setText(f"{camber_pos:.1f} %")
        self._modified = modify_airfoil(
            self._base_geom,
            thickness_scale_pct=float(self.thickness_spin.value()),
            camber_scale_pct=float(self.camber_spin.value()),
            thickness_pos_pct=thickness_pos,
            camber_pos_pct=camber_pos,
            te_gap_pct=float(self.te_gap_spin.value()),
            smooth_strength=float(self.smooth_strength_spin.value()),
            smooth_passes=int(self.smooth_passes_spin.value()),
        )
        self.preview.show_overlay(self._base_geom, self._modified)
        t_text, c_text = _metric_readout(self._modified)
        self.thickness_label.setText(t_text)
        self.camber_label.setText(c_text)
        dt = self._modified.max_thickness_pct - self._base_geom.max_thickness_pct
        dc = self._modified.max_camber_pct - self._base_geom.max_camber_pct
        self.delta_label.setText(
            f"Δ thickness {dt:+.2f} pts  |  Δ camber {dc:+.2f} pts  |  "
            f"TE gap {self._modified.te_gap_pct:.3f}%"
        )

    def accept(self) -> None:  # noqa: D401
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

    # ------------------------------------------------------------- accessors --
    def new_name(self) -> str:
        return " ".join(self.name_edit.text().split())

    def new_note(self) -> str:
        return " ".join(self.note_edit.text().split())

    def result_geometry(self) -> NormalizedAirfoil:
        return self._modified
