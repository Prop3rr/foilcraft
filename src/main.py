#!/usr/bin/env python3
"""Foilcraft — Airfoils management screen.

Run with:
    python src/main.py
    python src/main.py --db data/airfoils.db

Layout follows the classic "Airfoils management" screen:

* Left  : two-column table (Name | Note), sorting dropdown, live count
* Right : selected-airfoil preview (locked aspect ratio) with exact thickness /
          camber readout, instant name/note search, advanced parameter filter,
          geometric similarity matcher and the rib/template action button
* Menu  : Management, Import, Export, Process
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

# Make `python src/main.py` work without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Must be set before pyqtgraph picks a Qt binding.
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import numpy as np  # noqa: E402
from PySide6.QtCore import (  # noqa: E402
    QAbstractTableModel,
    QModelIndex,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import QAction, QFont, QIcon, QKeySequence, QPixmap  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from src import db  # noqa: E402
from src.airfoil_io import (  # noqa: E402
    ParsedAirfoilFile,
    export_dxf_outline,
    export_koo,
    export_lednicer_cor,
    export_pro,
    export_selig_dat,
    export_txt,
    normalize_parsed_airfoil,
    read_airfoil_file,
)
from src.dialogs import (  # noqa: E402
    FilterParametersDialog,
    ImportDialog,
    ParameterFilter,
    ProcessDialog,
)
from src.dialogs_extra import (  # noqa: E402
    BlendDialog,
    CompareDialog,
    GraphicalModifyDialog,
    NacaGeneratorDialog,
    NewAirfoilDialog,
    PreviewDialog,
    RepanelDialog,
    RoughnessDialog,
    ShapeCamberDialog,
    SmoothDistributionDialog,
    TargetModifyDialog,
    TrailingEdgeDialog,
)
from src.geometry import (  # noqa: E402
    AirfoilSignature,
    SimilarityResult,
    adjust_coordinates,
    apply_type4_modifications,
    normalized_from_selig,
    rank_similar_airfoils,
    signature_from_selig,
)
from src.plot_widget import AirfoilPlot  # noqa: E402
from src.polar_dialog import (  # noqa: E402
    TYPE4_COLORS,
    CpDialog,
    PolarType2Dialog,
    PolarType3Dialog,
    PolarType3ViewerDialog,
    PolarType4Dialog,
    PolarType4ViewerDialog,
    PolarViewerDialog,
    Type4PlotEntry,
    XFoilSettingsDialog,
    type4_plan_suffix,
)
from src.polars import load_xfoil_settings, run_xfoil_polar  # noqa: E402
from src.raster_import import import_raster_file  # noqa: E402
from src.resources import (  # noqa: E402
    exports_dir,
    resource_path,
    runtime_data_dir,
    samples_dir,
    xfoil_exe_path,
    xfoil_settings_path,
)
from src.rib_designer import RibDesignerDialog  # noqa: E402

APP_TITLE = "Airfoils management — Foilcraft"
SIMILAR_LIMIT = 20

SORT_ALPHABETICAL = "alphabetical"
SORT_THICKNESS = "thickness"
SORT_CAMBER = "camber"


# --------------------------------------------------------------------------- #
# Table model
# --------------------------------------------------------------------------- #
class AirfoilTableModel(QAbstractTableModel):
    """Lightweight two-column model: Name | Note."""

    HEADERS = ("Name", "Note")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._rows: list[db.AirfoilSummary] = []
        self._similarity: dict[int, SimilarityResult] | None = None

    def set_rows(
        self,
        rows: list[db.AirfoilSummary],
        similarity: dict[int, SimilarityResult] | None = None,
    ) -> None:
        self.beginResetModel()
        self._rows = list(rows)
        self._similarity = similarity
        self.endResetModel()

    def rows(self) -> list[db.AirfoilSummary]:
        return self._rows

    def airfoil_at(self, row: int) -> db.AirfoilSummary | None:
        if 0 <= row < len(self._rows):
            return self._rows[row]
        return None

    # Qt model API -----------------------------------------------------------
    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if (
            role == Qt.ItemDataRole.DisplayRole
            and orientation == Qt.Orientation.Horizontal
            and 0 <= section < len(self.HEADERS)
        ):
            return self.HEADERS[section]
        if (
            role == Qt.ItemDataRole.TextAlignmentRole
            and orientation == Qt.Orientation.Horizontal
        ):
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return None

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if not index.isValid():
            return None
        row = index.row()
        if not (0 <= row < len(self._rows)):
            return None
        airfoil = self._rows[row]
        col = index.column()

        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            if col == 0:
                return airfoil.name
            if col == 1:
                return airfoil.note or ""
            return None

        if role == Qt.ItemDataRole.ToolTipRole:
            lines = [airfoil.name]
            if airfoil.note:
                lines.append(airfoil.note)
            lines.append(
                f"Max thickness {airfoil.max_thickness_pct:.2f}% at "
                f"{airfoil.max_thickness_x_pct:.1f}% of the chord"
            )
            lines.append(
                f"Max camber {airfoil.max_camber_pct:.2f}% at "
                f"{airfoil.max_camber_x_pct:.1f}% of the chord"
            )
            lines.append("Custom / user airfoil" if airfoil.is_custom else "Legacy base library")
            if self._similarity and airfoil.id in self._similarity:
                res = self._similarity[airfoil.id]
                lines.append(
                    f"Similarity score {res.score:.4f} (surface RMSE {res.rmse:.4f}, "
                    f"Δ thickness {res.thickness_diff_pct:.2f} pts, "
                    f"Δ camber {res.camber_diff_pct:.2f} pts)"
                )
            return "\n".join(lines)

        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return None


@dataclass
class SimilarityState:
    target_id: int
    target_name: str
    ranked: list[int]
    results: dict[int, SimilarityResult]


# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
class MainWindow(QMainWindow):
    #: Emitted with the airfoil id when "Begin printing a rib..." is pressed;
    #: the Rib Designer (next milestone) can connect to this signal.
    ribDesignerRequested = Signal(int)

    def __init__(self, db_path: Path) -> None:
        super().__init__()
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None
        self._all_airfoils: list[db.AirfoilSummary] = []
        self._by_id: dict[int, db.AirfoilSummary] = {}
        self._current: db.AirfoilSummary | None = None
        self._current_coords: np.ndarray | None = None

        self._sort_mode = SORT_ALPHABETICAL
        self._param_filter: ParameterFilter | None = None
        self._similar: SimilarityState | None = None
        self._search_text = ""

        self._coord_cache: dict[int, np.ndarray] | None = None
        self._sig_cache: dict[int, AirfoilSignature] = {}

        self.setWindowTitle(APP_TITLE)
        _app_icon = resource_path("assets", "branding", "foilcraft.ico")
        if _app_icon.exists():
            self.setWindowIcon(QIcon(str(_app_icon)))
        self.resize(1280, 820)
        self.setMinimumSize(1000, 660)

        self._build_menus()
        self._build_ui()
        self._open_database()

    # ------------------------------------------------------------------ UI --
    def _build_menus(self) -> None:
        bar = self.menuBar()

        # ------------------------------------------------------- Management --
        m = bar.addMenu("&Management")
        self.act_new = self._add_action(m, "New airfoil...", self._new_airfoil)
        self.act_naca = self._add_action(
            m, "Generate new NACA airfoil...", self._generate_naca
        )
        self.act_modify_target = self._add_action(
            m, "Modify selected airfoil", self._modify_target_selected
        )
        self.act_modify_graphical = self._add_action(
            m, "Modify selected airfoil graphically", self._modify_graphical_selected
        )
        self.act_modify_shape_camber = self._add_action(
            m,
            "Modify external shape and camber of the selected airfoil graphically",
            self._modify_shape_camber_selected,
        )
        m.addSeparator()
        self.act_clone = self._add_action(
            m, "Clone selected airfoil", self._duplicate_selected
        )
        self.act_delete = self._add_action(
            m, "Delete selected airfoil", self._delete_selected
        )
        self.act_preview = self._add_action(
            m, "Preview selected airfoil", self._preview_selected
        )
        self.act_compare = self._add_action(
            m, "Airfoils comparing....", self._compare_airfoils
        )
        m.addSeparator()
        self.act_rename = self._add_action(
            m, "Rename airfoil…", self._rename_selected, "F2"
        )
        self.act_note = self._add_action(m, "Edit note…", self._edit_note_selected)
        m.addSeparator()
        self.act_exit = self._add_action(
            m, "Exit", self.close, QKeySequence.StandardKey.Quit
        )

        # ----------------------------------------------------------- Import --
        m = bar.addMenu("&Import")
        self.act_import_pro = self._add_action(
            m, "Import airfoil from a .PRO file", lambda: self._import_file(extension=".pro")
        )
        self.act_import_dat = self._add_action(
            m,
            "Import airfoil from a .DAT file",
            lambda: self._import_file(extension=".dat"),
            "Ctrl+I",
        )
        self.act_import_cor = self._add_action(
            m, "Import airfoil from a .COR file", lambda: self._import_file(extension=".cor")
        )
        self.act_import_koo = self._add_action(
            m, "Import airfoil from a .KOO", lambda: self._import_file(extension=".koo")
        )
        self.act_import_raster = self._add_action(
            m,
            "Import airfoil from a raster file (.BMP/.GIF/.TIF etc)",
            lambda: self._import_raster(),
        )
        m.addSeparator()
        self.act_apply_adjust = self._add_action(
            m, "Apply coordinates adjustment during importation", None, checkable=True, checked=True
        )
        self.act_apply_adjust.setToolTip(
            "When checked: de-rotate the LE→TE chord line to y=0, put LE at (0,0), "
            "normalize chord to 1.0 and cosine-resample to 201 points."
        )

        # ----------------------------------------------------------- Export --
        m = bar.addMenu("&Export")
        self.act_export_pro = self._add_action(
            m, "Export selected airfoil to a .PRO file", lambda: self._export_with("pro")
        )
        self.act_export_dat = self._add_action(
            m,
            "Export selected airfoil to a .DAT file",
            lambda: self._export_with("dat"),
            "Ctrl+E",
        )
        self.act_export_cor = self._add_action(
            m, "Export selected airfoil to a .COR file", lambda: self._export_with("cor")
        )
        self.act_export_koo = self._add_action(
            m, "Export selected airfoil to a .KOO file", lambda: self._export_with("koo")
        )
        self.act_export_txt = self._add_action(
            m, "Export selected airfoil to a .TXT file", lambda: self._export_with("txt")
        )
        m.addSeparator()
        self.act_export_dxf = self._add_action(
            m,
            "Export selected airfoil as DXF outline (unit chord)…",
            lambda: self._export_with("dxf"),
        )

        # ---------------------------------------------------------- Process --
        m = bar.addMenu("&Process")
        self.act_adjust_coords = self._add_action(
            m,
            "Adjust coordinates for selected airfoil (whose chord line isn't horizontal)",
            self._adjust_coordinates_selected,
        )
        m_xfoil = m.addMenu("XFoil airfoil processing")
        self.act_repanel = self._add_action(
            m_xfoil, "Repanel / cosine-distribute nodes", self._repanel_selected
        )
        self.act_te_gap = self._add_action(
            m_xfoil, "Set trailing edge gap", self._te_gap_selected
        )
        self.act_smooth_panel = self._add_action(
            m_xfoil, "Smooth panel distribution", self._smooth_panel_selected
        )
        m.addSeparator()
        self.act_process = self._add_action(
            m, "Process selected airfoil", self._modify_selected
        )
        self.act_blend_linear = self._add_action(
            m,
            "Generate a mix of two airfoils",
            lambda: self._blend_tool("linear"),
        )
        self.act_blend_parts = self._add_action(
            m,
            "Generate a new airfoil using upper/lower parts of different ones",
            lambda: self._blend_tool("parts"),
        )
        self.act_blend_thickness_camber = self._add_action(
            m,
            "Generate a new airfoil using thickness distribution and camber line of different airfoils",
            lambda: self._blend_tool("thickness_camber"),
        )
        self.act_blend_front_rear = self._add_action(
            m,
            "Generate a mix of two airfoils using different FRONT-REAR mix values",
            lambda: self._blend_tool("front_rear"),
        )
        self.act_blend_upper_lower = self._add_action(
            m,
            "Generate a new airfoil using UPPER/LOWER parts as a MIX of different ones",
            lambda: self._blend_tool("upper_lower_mix"),
        )
        self.act_blend_shape_camber = self._add_action(
            m,
            "Generate a new airfoil using external SHAPE and CAMBER line as a MIX of different ones",
            lambda: self._blend_tool("shape_camber_mix"),
        )
        m.addSeparator()
        self.act_roughness = self._add_action(
            m,
            "Check-decrease roughness of selected airfoil",
            self._roughness_selected,
        )

        # -------------------------------------------------------- Polars --
        m = bar.addMenu("&Polars")
        self.act_polar_direct = self._add_action(
            m,
            "Direct drawing of polars for selected airfoil (type 1)",
            lambda: self._open_polar_viewer("direct"),
        )
        self.act_polar_re = self._add_action(
            m,
            "Drawing polars: the same airfoil Vs different Re (type 1)",
            lambda: self._open_polar_viewer("type1"),
        )
        self.act_polar_airfoils = self._add_action(
            m,
            "Drawing polars: different airfoils Vs the same Re (type 2)",
            lambda: self._open_polar_viewer("type2"),
        )
        self.act_polar_alpha = self._add_action(
            m,
            "Drawing polars: the same airfoil Vs different alpha (type 3)",
            lambda: self._open_polar_viewer("type3"),
        )
        self.act_polar_advanced = self._add_action(
            m,
            "Drawing polars: free criteria - advanced (type 4)",
            lambda: self._open_polar_viewer("advanced"),
        )
        self.act_polar_cp = self._add_action(
            m,
            "Draw pressure coefficient Cp around the airfoil (and more...)",
            self._open_cp_dialog,
        )
        self.act_xfoil_settings = self._add_action(
            m, "XFoil settings", self._open_xfoil_settings
        )
        self._polar_actions = [
            self.act_polar_direct,
            self.act_polar_re,
            self.act_polar_airfoils,
            self.act_polar_alpha,
            self.act_polar_advanced,
            self.act_polar_cp,
            self.act_xfoil_settings,
        ]

        # ----------------------------------------------- Ribs-templates (3C) --
        m = bar.addMenu("&Ribs-templates")
        self.act_ribs = self._add_action(
            m,
            "Begin printing a rib or a template for the selected airfoil",
            self._on_rib_clicked,
        )

        # ------------------------------------------------------------- Help --
        m = bar.addMenu("&Help")
        self.act_about = self._add_action(m, "About Foilcraft", self._show_about_dialog)

        self._selection_actions = [
            self.act_modify_target,
            self.act_modify_graphical,
            self.act_modify_shape_camber,
            self.act_clone,
            self.act_delete,
            self.act_preview,
            self.act_compare,
            self.act_rename,
            self.act_note,
            self.act_export_pro,
            self.act_export_dat,
            self.act_export_cor,
            self.act_export_koo,
            self.act_export_txt,
            self.act_export_dxf,
            self.act_adjust_coords,
            self.act_repanel,
            self.act_te_gap,
            self.act_smooth_panel,
            self.act_process,
            self.act_blend_linear,
            self.act_blend_parts,
            self.act_blend_thickness_camber,
            self.act_blend_front_rear,
            self.act_blend_upper_lower,
            self.act_blend_shape_camber,
            self.act_roughness,
        ]
        for act in self._selection_actions:
            act.setEnabled(False)

    def _add_action(
        self, menu, text: str, slot, shortcut=None, *, checkable: bool = False, checked: bool = False
    ) -> QAction:
        act = QAction(text, self)
        if shortcut is not None:
            act.setShortcut(shortcut)
        if checkable:
            act.setCheckable(True)
            act.setChecked(checked)
        if slot is not None:
            act.triggered.connect(slot)
        menu.addAction(act)
        return act

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(5)

        # ================= Left pane: airfoil table =================
        left = QFrame(splitter)
        left.setFrameShape(QFrame.Shape.NoFrame)
        left.setMinimumWidth(400)
        left.setMaximumWidth(640)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(10, 10, 6, 10)
        left_layout.setSpacing(6)

        list_label = QLabel("List of airfoils found in database:", left)
        left_layout.addWidget(list_label)

        self._table_model = AirfoilTableModel(self)
        self.table = QTableView(left)
        self.table.setModel(self._table_model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setShowGrid(False)
        self.table.setSortingEnabled(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(24)
        header = self.table.horizontalHeader()
        header.setHighlightSections(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 250)
        self.table.setStyleSheet(
            "QTableView { font-size: 10pt; selection-background-color: #1d4ed8; "
            "selection-color: white; }"
        )
        self.table.selectionModel().currentRowChanged.connect(self._on_current_row_changed)
        left_layout.addWidget(self.table, 1)

        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        self.sort_combo = QComboBox(left)
        self.sort_combo.addItem("Alphabetical sorting", SORT_ALPHABETICAL)
        self.sort_combo.addItem("Max thickness", SORT_THICKNESS)
        self.sort_combo.addItem("Max camber", SORT_CAMBER)
        self.sort_combo.setToolTip("Sort order of the airfoil list")
        self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        bottom.addWidget(self.sort_combo)
        bottom.addStretch(1)
        self.count_label = QLabel("0 airfoils in list", left)
        count_font = QFont(self.count_label.font())
        count_font.setBold(True)
        self.count_label.setFont(count_font)
        bottom.addWidget(self.count_label)
        left_layout.addLayout(bottom)

        # ================= Right pane: preview + actions =================
        right = QFrame(splitter)
        right.setFrameShape(QFrame.Shape.NoFrame)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 10, 12, 10)
        right_layout.setSpacing(8)

        top_row = QHBoxLayout()
        selected_prefix = QLabel("Selected airfoil:", right)
        top_row.addWidget(selected_prefix)
        self.name_label = QLabel("—", right)
        name_font = QFont(self.name_label.font())
        name_font.setPointSize(name_font.pointSize() + 3)
        name_font.setBold(True)
        self.name_label.setFont(name_font)
        self.name_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        top_row.addWidget(self.name_label, 1)
        right_layout.addLayout(top_row)

        self.preview = AirfoilPlot(right, min_height=250)
        self.preview.setMaximumHeight(370)
        self.preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        right_layout.addWidget(self.preview, 1)

        # Airfoil parameters are always directly visible when an airfoil is selected.
        # The card uses its own light background + dark text so the readout stays
        # readable in both Windows light and dark themes (and matches the white plot).
        self.param_card = QFrame(right)
        self.param_card.setObjectName("parameterCard")
        self.param_card.setStyleSheet(
            "QFrame#parameterCard {"
            " background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; }"
            "QLabel#parameterValue { color: #0f172a; font-size: 10.5pt; }"
        )
        card_layout = QVBoxLayout(self.param_card)
        card_layout.setContentsMargins(10, 7, 10, 7)
        card_layout.setSpacing(3)
        self.thickness_label = QLabel("", self.param_card)
        self.thickness_label.setObjectName("parameterValue")
        self.thickness_label.setTextFormat(Qt.TextFormat.RichText)
        self.thickness_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        card_layout.addWidget(self.thickness_label)
        self.camber_label = QLabel("", self.param_card)
        self.camber_label.setObjectName("parameterValue")
        self.camber_label.setTextFormat(Qt.TextFormat.RichText)
        self.camber_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        card_layout.addWidget(self.camber_label)
        right_layout.addWidget(self.param_card)

        # Instant search below the preview.
        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        search_caption = QLabel("Filter by name →", right)
        search_row.addWidget(search_caption)
        self.search_edit = QLineEdit(right)
        self.search_edit.setPlaceholderText("Type part of a name or note (instant filter)…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._on_search_changed)
        search_row.addWidget(self.search_edit, 1)
        right_layout.addLayout(search_row)

        # Active-filter banner + Clear filter reset.
        self.filter_info_label = QLabel("", right)
        self.filter_info_label.setWordWrap(True)
        self.filter_info_label.setVisible(False)
        self.clear_filter_button = QPushButton("Clear filter", right)
        self.clear_filter_button.setToolTip(
            "Reset the similarity matcher, parameter filter and name/note search"
        )
        self.clear_filter_button.clicked.connect(self._clear_filters)
        self.clear_filter_button.setVisible(False)
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        filter_row.addWidget(self.filter_info_label, 1)
        filter_row.addWidget(self.clear_filter_button, 0, Qt.AlignmentFlag.AlignRight)
        right_layout.addLayout(filter_row)

        # Action buttons (same order as the classic management screen).
        self.btn_params = QPushButton("Filter by parameters (advanced)…", right)
        self.btn_params.setMinimumHeight(34)
        self.btn_params.clicked.connect(self._open_parameter_filter)
        right_layout.addWidget(self.btn_params)

        self.btn_similar = QPushButton("Show airfoils similar to the selected one…", right)
        self.btn_similar.setMinimumHeight(34)
        self.btn_similar.setToolTip(
            f"Rank the {SIMILAR_LIMIT} closest airfoils by geometric similarity "
            "(surface RMSE + thickness/camber difference)"
        )
        self.btn_similar.clicked.connect(self._show_similar)
        self.btn_similar.setEnabled(False)
        right_layout.addWidget(self.btn_similar)

        self.btn_rib = QPushButton(
            "Begin printing a rib or a template for the selected airfoil", right
        )
        self.btn_rib.setObjectName("ribButton")
        self.btn_rib.setMinimumHeight(54)
        self.btn_rib.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rib.setStyleSheet(
            "QPushButton#ribButton {"
            " background-color: #1d4ed8; color: white; border: none;"
            " border-radius: 6px; padding: 10px 16px; font-size: 11pt;"
            " font-weight: 600; }"
            "QPushButton#ribButton:hover { background-color: #1e40af; }"
            "QPushButton#ribButton:pressed { background-color: #1e3a8a; }"
            "QPushButton#ribButton:disabled { background-color: #cbd5e1; color: #64748b; }"
        )
        self.btn_rib.clicked.connect(self._on_rib_clicked)
        self.btn_rib.setEnabled(False)
        right_layout.addWidget(self.btn_rib)

        exit_row = QHBoxLayout()
        exit_row.addStretch(1)
        self.exit_button = QPushButton("Exit", right)
        self.exit_button.setMinimumWidth(90)
        self.exit_button.clicked.connect(self.close)
        exit_row.addWidget(self.exit_button)
        right_layout.addLayout(exit_row)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 780])
        self.setCentralWidget(splitter)

        self.statusBar().showMessage("Ready")

    # -------------------------------------------------------------- database --
    def _open_database(self) -> None:
        if not self.db_path.exists():
            self._show_database_missing()
            return
        try:
            self._conn = db.connect(self.db_path)
            self._reload_all(preserve_id=None)
        except Exception as exc:  # noqa: BLE001
            self._show_database_missing(str(exc))

    def _show_database_missing(self, detail: str = "") -> None:
        self.count_label.setText("database not found")
        self.name_label.setText("Airfoil database not found")
        msg = (
            f"Could not open:\n{self.db_path}\n\n"
            "Build it first with:\n    python scripts/ingest_airfoils.py"
        )
        if detail:
            msg += f"\n\nDetails: {detail}"
        self.thickness_label.setText(msg)
        self.thickness_label.setWordWrap(True)
        self.camber_label.setText("")
        self.statusBar().showMessage("Database missing — run scripts/ingest_airfoils.py")
        self.btn_rib.setEnabled(False)
        self.btn_similar.setEnabled(False)

    def _reload_all(self, preserve_id: int | None = None) -> None:
        """Re-read the airfoil table from SQLite and refresh the visible list."""
        assert self._conn is not None
        self._all_airfoils = db.list_airfoils(self._conn)
        self._by_id = {a.id: a for a in self._all_airfoils}
        self._invalidate_signature_cache()

        if self._similar is not None and self._similar.target_id not in self._by_id:
            self._similar = None
        if self._current is not None and self._current.id not in self._by_id:
            self._current = None
            self._current_coords = None

        self._refresh_view(preferred_id=preserve_id)
        self.statusBar().showMessage(
            f"Database: {self.db_path}  |  {len(self._all_airfoils)} airfoils"
        )

    def _invalidate_signature_cache(self) -> None:
        self._coord_cache = None
        self._sig_cache = {}

    def _names_lower(self) -> set[str]:
        return {a.name.lower() for a in self._all_airfoils}

    # ------------------------------------------------------- list refreshing --
    def _sort_rows(self, rows: list[db.AirfoilSummary]) -> list[db.AirfoilSummary]:
        if self._sort_mode == SORT_THICKNESS:
            return sorted(rows, key=lambda a: (-a.max_thickness_pct, a.name.lower(), a.id))
        if self._sort_mode == SORT_CAMBER:
            return sorted(rows, key=lambda a: (-a.max_camber_pct, a.name.lower(), a.id))
        return sorted(rows, key=lambda a: (a.name.lower(), a.id))

    def _refresh_view(self, preferred_id: int | None = None) -> None:
        rows = list(self._all_airfoils)

        # 1. Advanced parameter filter.
        if self._param_filter is not None and self._param_filter.is_active:
            rows = [a for a in rows if self._param_filter.matches(a)]

        # 2. Similarity ranking (list shows the closest matches, closest first).
        sim_scores: dict[int, SimilarityResult] | None = None
        if self._similar is not None:
            rank = {aid: i for i, aid in enumerate(self._similar.ranked)}
            rows = [a for a in rows if a.id in rank]
            rows.sort(key=lambda a: (rank[a.id], a.name.lower()))
            sim_scores = self._similar.results
        else:
            rows = self._sort_rows(rows)

        # 3. Instant name / note search.
        tokens = self._search_text.lower().split()
        if tokens:
            def _matches(airfoil: db.AirfoilSummary) -> bool:
                haystack = f"{airfoil.name} {airfoil.note or ''}".lower()
                return all(tok in haystack for tok in tokens)

            rows = [a for a in rows if _matches(a)]

        preferred = preferred_id
        if preferred is None and self._current is not None:
            preferred = self._current.id

        self._table_model.set_rows(rows, similarity=sim_scores)

        total = len(self._all_airfoils)
        if len(rows) == total:
            self.count_label.setText(f"{total} airfoils in list")
        else:
            self.count_label.setText(f"{len(rows)} of {total} airfoils in list")
        self._update_filter_banner()

        if not rows:
            self._clear_selection_and_preview()
            return

        target_row = 0
        if preferred is not None:
            for row_index, airfoil in enumerate(rows):
                if airfoil.id == preferred:
                    target_row = row_index
                    break
        self._select_row(target_row)

    def _select_row(self, row: int) -> None:
        index = self._table_model.index(row, 0)
        if not index.isValid():
            return
        airfoil = self._table_model.airfoil_at(row)
        self.table.setCurrentIndex(index)
        self.table.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtCenter)
        # Ensure the preview updates even if setCurrentIndex did not emit (e.g.
        # when it was already the current index before a model reset).
        if airfoil is not None and (
            self._current is None or self._current.id != airfoil.id or self._current_coords is None
        ):
            self._show_airfoil(airfoil)

    def _clear_selection_and_preview(self) -> None:
        self._current = None
        self._current_coords = None
        self.preview.clear()
        self.name_label.setText("No airfoil matches the current filters")
        self.thickness_label.setText("")
        self.camber_label.setText("")
        self._update_actions()

    def _update_filter_banner(self) -> None:
        parts: list[str] = []
        if self._param_filter is not None and self._param_filter.is_active:
            parts.append("Parameter filter: " + self._param_filter.describe())
        if self._similar is not None:
            parts.append(
                f"Similar to “{self._similar.target_name}” — {len(self._similar.ranked)} "
                "closest airfoils (lower score = closer)"
            )
        query = self._search_text.strip()
        if query:
            parts.append(f"Search: “{query}”")
        active = bool(parts)
        # Keep the active-filter banner readable in both light and dark themes.
        window_color = self.palette().color(self.backgroundRole())
        accent = "#93c5fd" if window_color.lightness() < 128 else "#1d4ed8"
        self.filter_info_label.setStyleSheet(f"color: {accent}; font-size: 9pt; font-weight: 600;")
        self.filter_info_label.setText("   |   ".join(parts))
        self.filter_info_label.setVisible(active)
        self.clear_filter_button.setVisible(active)
        # Sorting by similarity ignores the dropdown; disable it in that mode.
        self.sort_combo.setEnabled(self._similar is None)
        self.sort_combo.setToolTip(
            "Similarity order is active — clear the filter to use sorting"
            if self._similar is not None
            else "Sort order of the airfoil list"
        )
        self.btn_params.setText(
            "Filter by parameters (advanced)…"
            + ("  ● active" if self._param_filter is not None and self._param_filter.is_active else "")
        )

    # --------------------------------------------------------------- signals --
    def _on_current_row_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if not current.isValid():
            return
        airfoil = self._table_model.airfoil_at(current.row())
        if airfoil is None:
            return
        self._show_airfoil(airfoil)

    def _on_sort_changed(self, index: int) -> None:
        mode = self.sort_combo.itemData(index)
        if not mode:
            return
        self._sort_mode = str(mode)
        self._refresh_view(preferred_id=self._current.id if self._current else None)

    def _on_search_changed(self, text: str) -> None:
        self._search_text = text
        self._refresh_view(preferred_id=self._current.id if self._current else None)

    def _show_airfoil(self, summary: db.AirfoilSummary) -> None:
        if self._conn is None:
            return
        try:
            coords = db.load_coordinates(self._conn, summary.id)
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Failed to load coordinates: {exc}")
            return
        if coords.shape[0] < 5:
            self.statusBar().showMessage(f"Airfoil {summary.name!r} has no usable coordinates")
            return
        try:
            geom = normalized_from_selig(coords)
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Invalid coordinates for {summary.name!r}: {exc}")
            return

        self._current = summary
        self._current_coords = coords
        self.name_label.setText(summary.name)
        self.preview.show_airfoil(geom)
        self.thickness_label.setText(
            f"Max thickness <b>{geom.max_thickness_pct:.2f}%</b> at "
            f"<b>{geom.max_thickness_x_pct:.1f}%</b> of the chord"
        )
        self.camber_label.setText(
            f"Max camber <b>{geom.max_camber_pct:.2f}%</b> at "
            f"<b>{geom.max_camber_x_pct:.1f}%</b> of the chord"
        )
        if self._similar is not None and summary.id in self._similar.results:
            res = self._similar.results[summary.id]
            self.statusBar().showMessage(
                f"Similar to “{self._similar.target_name}” — score {res.score:.4f}  |  "
                f"surface RMSE {res.rmse:.4f}  |  Δ thickness {res.thickness_diff_pct:.2f} pts  |  "
                f"Δ camber {res.camber_diff_pct:.2f} pts"
            )
        else:
            self.statusBar().showMessage(
                f"{summary.name}  |  {summary.n_points} points  |  "
                + ("custom airfoil" if summary.is_custom else "legacy base library")
            )
        self._update_actions()

    def _update_actions(self) -> None:
        has_current = self._current is not None
        for act in self._selection_actions:
            act.setEnabled(has_current)
        self.btn_similar.setEnabled(has_current)
        self.btn_rib.setEnabled(has_current)
        if self._conn is None:
            for act in self._selection_actions:
                act.setEnabled(False)

    # ------------------------------------------------------------- filtering --
    def _open_parameter_filter(self) -> None:
        dialog = FilterParametersDialog(self, self._param_filter)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.values()
            self._param_filter = values if values.is_active else None
            self._refresh_view(preferred_id=self._current.id if self._current else None)

    def _reset_view_filters(self) -> None:
        """Silently clear similarity, parameter and search filters (no refresh)."""
        self._param_filter = None
        self._similar = None
        self._search_text = ""
        self.search_edit.blockSignals(True)
        self.search_edit.clear()
        self.search_edit.blockSignals(False)

    def _clear_filters(self) -> None:
        self._reset_view_filters()
        self._refresh_view(preferred_id=self._current.id if self._current else None)

    # ------------------------------------------------------------ similarity --
    def _ensure_signatures(self) -> None:
        if self._coord_cache is None:
            assert self._conn is not None
            self._coord_cache = db.load_all_coordinates(self._conn)
            self._sig_cache = {}

    def _signature_for(self, summary: db.AirfoilSummary) -> AirfoilSignature:
        cached = self._sig_cache.get(summary.id)
        if cached is not None:
            return cached
        self._ensure_signatures()
        assert self._coord_cache is not None
        coords = self._coord_cache.get(summary.id)
        if coords is None or coords.shape[0] < 5:
            raise ValueError(f"no coordinates for {summary.name!r}")
        signature = signature_from_selig(
            coords,
            max_thickness_pct=summary.max_thickness_pct,
            max_camber_pct=summary.max_camber_pct,
        )
        self._sig_cache[summary.id] = signature
        return signature

    def _show_similar(self) -> None:
        if self._current is None or self._conn is None:
            return
        target = self._current
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._ensure_signatures()
            target_sig = self._signature_for(target)
            candidates = [
                (a.id, self._signature_for(a))
                for a in self._all_airfoils
                if a.id != target.id
            ]
            ranked = rank_similar_airfoils(
                target_sig, candidates, top_n=SIMILAR_LIMIT, exclude_ids=(target.id,)
            )
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Similarity matcher", f"Could not compute similarity:\n{exc}")
            return
        QApplication.restoreOverrideCursor()

        if not ranked:
            QMessageBox.information(
                self, "Similarity matcher", "There are no other airfoils to compare against."
            )
            return
        self._similar = SimilarityState(
            target_id=target.id,
            target_name=target.name,
            ranked=[aid for aid, _ in ranked],
            results=dict(ranked),
        )
        self._refresh_view(preferred_id=None)

    # ------------------------------------------------------------- management --
    def _rename_selected(self) -> None:
        if self._current is None or self._conn is None:
            return
        current = self._current
        new_name, ok = QInputDialog.getText(
            self, "Rename airfoil", "New name:", QLineEdit.EchoMode.Normal, current.name
        )
        if not ok:
            return
        new_name = " ".join(new_name.split())
        if not new_name or new_name == current.name:
            return
        try:
            db.update_airfoil(self._conn, current.id, name=new_name)
        except sqlite3.IntegrityError:
            QMessageBox.warning(
                self,
                "Rename airfoil",
                f"An airfoil named {new_name!r} already exists. Choose another name.",
            )
            return
        self._reload_all(preserve_id=current.id)
        self.statusBar().showMessage(f"Renamed to “{new_name}”")

    def _edit_note_selected(self) -> None:
        if self._current is None or self._conn is None:
            return
        current = self._current
        text, ok = QInputDialog.getMultiLineText(
            self, "Edit note", f"Note for {current.name}:", current.note or ""
        )
        if not ok:
            return
        db.update_airfoil(self._conn, current.id, note=text, note_is_set=True)
        self._reload_all(preserve_id=current.id)
        self.statusBar().showMessage(f"Updated note for “{current.name}”")

    def _duplicate_selected(self) -> None:
        if self._current is None or self._conn is None:
            return
        current = self._current
        try:
            new_id = db.duplicate_airfoil(self._conn, current.id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Duplicate airfoil", str(exc))
            return
        self._reset_view_filters()
        self._reload_all(preserve_id=new_id)
        copy = self._by_id.get(new_id)
        self.statusBar().showMessage(
            f"Duplicated “{current.name}” as “{copy.name if copy else new_id}”"
        )

    def _delete_selected(self) -> None:
        if self._current is None or self._conn is None:
            return
        current = self._current
        answer = QMessageBox.question(
            self,
            "Delete selected airfoil",
            f"Delete “{current.name}” from the SQLite database?\n\n"
            "The legacy source database is not modified; this only affects data/airfoils.db "
            "and cannot be undone (rebuild it with scripts/ingest_airfoils.py if needed).",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            db.delete_airfoil(self._conn, current.id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Delete selected airfoil", str(exc))
            return
        self._current = None
        self._reload_all(preserve_id=None)
        self.statusBar().showMessage(f"Deleted “{current.name}”")
        self._update_actions()

    # --------------------------------------------- management: generators --
    def _insert_geometry(
        self,
        name: str,
        note: str,
        geom,
        *,
        n_upper_raw: int | None = None,
        n_lower_raw: int | None = None,
        status: str | None = None,
    ) -> int | None:
        """Save a generated/modified geometry as a new user airfoil."""
        if self._conn is None:
            return None
        try:
            new_id = db.create_airfoil(
                self._conn,
                name,
                note,
                geom,
                n_upper_raw=n_upper_raw,
                n_lower_raw=n_lower_raw,
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Save airfoil", str(exc))
            return None
        # Clear active search / filters so the newly saved airfoil is visible and selected.
        self._reset_view_filters()
        self._reload_all(preserve_id=new_id)
        self.statusBar().showMessage(status or f"Saved new airfoil “{name}”")
        return new_id

    def _run_save_dialog(self, dialog, status: str | None = None) -> int | None:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return self._insert_geometry(
            dialog.new_name(), dialog.new_note(), dialog.result_geometry(), status=status
        )

    def _selected_geom(self):
        """Return ``(summary, NormalizedAirfoil)`` for the selected airfoil or (None, None)."""
        if self._current is None or self._conn is None:
            return None, None
        summary = self._current
        try:
            coords = db.load_coordinates(self._conn, summary.id)
            geom = normalized_from_selig(coords)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Airfoil geometry", f"Could not load coordinates:\n{exc}")
            return None, None
        return summary, geom

    def _new_airfoil(self) -> int | None:
        if self._conn is None:
            return None
        return self._run_save_dialog(NewAirfoilDialog(self, self._names_lower()))

    def _generate_naca(self) -> int | None:
        if self._conn is None:
            return None
        return self._run_save_dialog(NacaGeneratorDialog(self, self._names_lower()))

    def _modify_target_selected(self) -> int | None:
        summary, geom = self._selected_geom()
        if summary is None:
            return None
        dialog = TargetModifyDialog(self, summary, geom, self._names_lower())
        return self._run_save_dialog(dialog)

    def _modify_graphical_selected(self) -> int | None:
        summary, geom = self._selected_geom()
        if summary is None:
            return None
        dialog = GraphicalModifyDialog(self, summary, geom, self._names_lower())
        return self._run_save_dialog(dialog)

    def _modify_shape_camber_selected(self) -> int | None:
        summary, geom = self._selected_geom()
        if summary is None:
            return None
        dialog = ShapeCamberDialog(self, summary, geom, self._names_lower())
        return self._run_save_dialog(dialog)

    def _preview_selected(self) -> None:
        summary, geom = self._selected_geom()
        if summary is None:
            return
        PreviewDialog(self, summary, geom).exec()

    def _compare_airfoils(self) -> None:
        if self._conn is None:
            return
        conn = self._conn

        def _load(airfoil_id: int) -> np.ndarray:
            return db.load_coordinates(conn, airfoil_id)

        dialog = CompareDialog(
            self,
            self._all_airfoils,
            _load,
            initial_id=self._current.id if self._current else None,
        )
        dialog.exec()

    # --------------------------------------------- management: process tools --
    def _adjust_coordinates_selected(self) -> int | None:
        if self._current is None or self._conn is None:
            return None
        current = self._current
        try:
            coords = db.load_coordinates(self._conn, current.id)
            adjusted = adjust_coordinates(coords)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Adjust coordinates", str(exc))
            return None
        name = db.unique_name(self._conn, f"{current.name} (adjusted)")
        note = (
            f"Coordinates adjusted from {current.name}: LE=(0,0), chord line to y=0, "
            "unit chord, cosine-resampled"
        )
        return self._insert_geometry(name, note, adjusted, status=f"Coordinates adjusted → “{name}”")

    def _repanel_selected(self) -> int | None:
        summary, geom = self._selected_geom()
        if summary is None:
            return None
        return self._run_save_dialog(RepanelDialog(self, summary, geom, self._names_lower()))

    def _te_gap_selected(self) -> int | None:
        summary, geom = self._selected_geom()
        if summary is None:
            return None
        return self._run_save_dialog(TrailingEdgeDialog(self, summary, geom, self._names_lower()))

    def _smooth_panel_selected(self) -> int | None:
        summary, geom = self._selected_geom()
        if summary is None:
            return None
        return self._run_save_dialog(SmoothDistributionDialog(self, summary, geom, self._names_lower()))

    def _roughness_selected(self) -> int | None:
        summary, geom = self._selected_geom()
        if summary is None:
            return None
        return self._run_save_dialog(RoughnessDialog(self, summary, geom, self._names_lower()))

    def _blend_tool(self, mode: str) -> int | None:
        if self._conn is None or self._current is None:
            return None
        conn = self._conn

        def _load(airfoil_id: int):
            return normalized_from_selig(db.load_coordinates(conn, airfoil_id))

        dialog = BlendDialog(
            self, mode, self._all_airfoils, _load, self._current.id, self._names_lower()
        )
        return self._run_save_dialog(dialog)

    # ----------------------------------------------------------------- import --
    def _import_file(
        self, path: str | Path | None = None, *, extension: str | None = None
    ) -> int | None:
        """Import a Selig/Lednicer coordinate file through the preview dialog."""
        if self._conn is None:
            return None
        ext = (extension or ".dat").lower()
        titles = {
            ".pro": ("Import airfoil from a .PRO file", "Airfoil .PRO (*.pro);;All files (*)"),
            ".dat": ("Import airfoil from a .DAT file", "Selig airfoil (*.dat);;All files (*)"),
            ".cor": ("Import airfoil from a .COR file", "Airfoil coordinates (*.cor);;All files (*)"),
            ".koo": ("Import airfoil from a .KOO", "KOO airfoil (*.koo);;All files (*)"),
        }
        if path is None:
            title, flt = titles.get(ext, ("Import airfoil coordinates", "All files (*)"))
            start_dir = samples_dir()
            path, _ = QFileDialog.getOpenFileName(
                self, title, str(start_dir if start_dir.exists() else runtime_data_dir()), flt
            )
            if not path:
                return None
        p = Path(path)
        adjust = bool(self.act_apply_adjust.isChecked())
        try:
            parsed: ParsedAirfoilFile = read_airfoil_file(p)
            geom = normalize_parsed_airfoil(parsed, adjust=adjust)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(
                self, "Import failed", f"Could not import {p.name}:\n{exc}"
            )
            return None

        info = (
            f"<b>File:</b> {p.name} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Detected format:</b> {parsed.format.capitalize()} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Raw points:</b> {parsed.n_points} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Coordinates adjustment:</b> {'On' if adjust else 'Off'}"
        )
        dialog = ImportDialog(
            self,
            p,
            parsed,
            geom,
            existing_names=self._names_lower(),
            default_note=f"Imported from {p.name}",
            info_override=info,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        name, note = dialog.values()
        try:
            new_id = db.create_airfoil(
                self._conn,
                name,
                note,
                geom,
                n_upper_raw=len(parsed.upper_points),
                n_lower_raw=len(parsed.lower_points),
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Import failed", str(exc))
            return None
        self._reset_view_filters()
        self._reload_all(preserve_id=new_id)
        self.statusBar().showMessage(
            f"Imported {p.name} as “{name}” (detected {parsed.format.capitalize()} format)"
        )
        return new_id

    def _import_raster(
        self, path: str | Path | None = None, *, invert: bool = False
    ) -> int | None:
        """Import an airfoil silhouette from a raster image (.BMP/.GIF/.TIF/...)."""
        if self._conn is None:
            return None
        if path is None:
            start_dir = runtime_data_dir()
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Import airfoil from a raster file (.BMP/.GIF/.TIF etc)",
                str(start_dir if start_dir.exists() else PROJECT_ROOT),
                "Raster images (*.bmp *.gif *.tif *.tiff *.png *.jpg *.jpeg);;All files (*)",
            )
            if not path:
                return None
        p = Path(path)
        adjust = bool(self.act_apply_adjust.isChecked())
        try:
            result = import_raster_file(p, invert=invert, adjust=adjust)
            geom = result.geom
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Raster import failed", f"Could not trace {p.name}:\n{exc}")
            return None
        placeholder = ParsedAirfoilFile(
            name=result.name, format="raster", upper_points=[], lower_points=[]
        )
        info = (
            f"<b>File:</b> {p.name} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Detected format:</b> Raster silhouette &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Foreground columns:</b> {result.foreground_columns} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Coordinates adjustment:</b> {'On' if adjust else 'Off'}"
        )
        dialog = ImportDialog(
            self,
            p,
            placeholder,
            geom,
            existing_names=self._names_lower(),
            default_note=f"Traced from raster image {p.name}",
            info_override=info,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        name, note = dialog.values()
        new_id = self._insert_geometry(
            name, note, geom,
            status=f"Imported raster {p.name} as “{name}”",
        )
        return new_id

    # ----------------------------------------------------------------- export --
    @staticmethod
    def _safe_filename(name: str) -> str:
        cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name).strip(" .")
        return cleaned or "airfoil"

    def _export_with(self, kind: str, path: str | Path | None = None) -> Path | None:
        """Export the selected airfoil in one of the supported formats."""
        if self._current is None or self._conn is None:
            return None
        current = self._current
        coords = db.load_coordinates(self._conn, current.id)
        specs = {
            "pro": ("Export selected airfoil to a .PRO file", ".pro", "Airfoil .PRO (*.pro)",
                    lambda p: export_pro(p, current.name, coords, current.note)),
            "dat": ("Export selected airfoil to a .DAT file", ".dat", "Selig airfoil (*.dat)",
                    lambda p: export_selig_dat(p, current.name, coords)),
            "cor": ("Export selected airfoil to a .COR file", ".cor", "Lednicer / per-surface .COR (*.cor)",
                    lambda p: export_lednicer_cor(p, current.name, coords)),
            "koo": ("Export selected airfoil to a .KOO file", ".koo", "KOO airfoil (*.koo)",
                    lambda p: export_koo(p, current.name, coords)),
            "txt": ("Export selected airfoil to a .TXT file", ".txt", "Text table (*.txt)",
                    lambda p: export_txt(p, current.name, coords)),
            "dxf": ("Export selected airfoil as DXF outline (unit chord)…", ".dxf", "DXF outline (*.dxf)",
                    lambda p: export_dxf_outline(p, coords)),
        }
        if kind not in specs:
            raise ValueError(f"unknown export kind: {kind!r}")
        title, ext, flt, writer = specs[kind]
        if path is None:
            out_dir = exports_dir()
            default = str(out_dir / f"{self._safe_filename(current.name)}{ext}")
            path, _ = QFileDialog.getSaveFileName(self, title, default, flt)
            if not path:
                return None
        p = Path(path)
        if p.suffix.lower() != ext:
            p = p.with_suffix(ext)
        try:
            writer(p)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Export failed", str(exc))
            return None
        self.statusBar().showMessage(f"Exported “{current.name}” to {p}")
        return p

    def _export_dat(self, path: str | Path | None = None) -> Path | None:
        return self._export_with("dat", path)

    def _export_dxf(self, path: str | Path | None = None) -> Path | None:
        return self._export_with("dxf", path)

    # ---------------------------------------------------------------- process --
    def _modify_selected(self) -> int | None:
        """Process selected airfoil: combined thickness/camber/TE/smoothing dialog."""
        summary, base_geom = self._selected_geom()
        if summary is None:
            return None
        dialog = ProcessDialog(self, summary, base_geom, existing_names=self._names_lower())
        return self._run_save_dialog(dialog)

    # ----------------------------------------------------- Polars Suite (3C) --
    def _show_polar_viewer(self, dialog: PolarViewerDialog) -> None:
        # Open the viewer MODELESS (show(), not exec()): a modal dialog blocks
        # input to every other top-level window, which made popped-out charts
        # unclickable and stuck behind the viewer.  Keep a reference until closed.
        if not hasattr(self, "_polar_viewers"):
            self._polar_viewers = []
        self._polar_viewers.append(dialog)
        dialog.finished.connect(lambda _result=0, d=dialog: self._forget_polar_viewer(d))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        self.statusBar().showMessage(
            "Polars viewer opened — double-click a chart to pop it out (modeless viewer)", 5000
        )

    def _open_polar_viewer(self, mode: str) -> None:
        if self._conn is None:
            return
        if mode == "type2":
            self._open_type2_polars()
            return
        if mode == "type3":
            self._open_type3_polars()
            return
        if mode in ("advanced", "type4"):
            self._open_type4_polars()
            return
        dialog = PolarViewerDialog(
            self,
            self._conn,
            self._current.id if self._current is not None else None,
            initial_mode=mode,
            xfoil_exe=xfoil_exe_path(),
            settings_path=xfoil_settings_path(),
        )
        self._show_polar_viewer(dialog)

    def _open_type2_polars(self) -> None:
        """Type 2 workflow: select several airfoils + ONE Reynolds number, then draw."""
        if self._conn is None:
            return
        setup = PolarType2Dialog(self, self._conn, self._current.id if self._current is not None else None)
        if setup.exec() != QDialog.DialogCode.Accepted:
            return
        req = setup.request()
        polar_ids: list[int] = []
        missing_ids: list[int] = []
        for aid in req.airfoil_ids:
            found = db.find_polar_at_re(self._conn, aid, req.reynolds)
            if found is not None:
                polar_ids.append(int(found.id))
            else:
                missing_ids.append(int(aid))

        failures: list[str] = []
        if missing_ids and req.recompute:
            exe = xfoil_exe_path()
            if exe is None:
                QMessageBox.warning(
                    self, "Re-compute polars",
                    "Xfoil.exe was not found; cannot compute the missing polars automatically.",
                )
            else:
                settings = load_xfoil_settings(xfoil_settings_path())
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    for aid in missing_ids:
                        summary = db.get_airfoil(self._conn, aid)
                        if summary is None:
                            continue
                        try:
                            geom = normalized_from_selig(db.load_coordinates(self._conn, aid))
                            self.statusBar().showMessage(
                                f"Computing XFoil polar for {summary.name} at Re {req.reynolds:,.0f}…"
                            )
                            QApplication.processEvents()
                            res = run_xfoil_polar(
                                exe, geom,
                                reynolds=req.reynolds, mach=float(settings.mach), ncrit=float(settings.ncrit),
                                alpha_start=req.alpha_start, alpha_end=req.alpha_end, alpha_step=req.alpha_step,
                                polar_type=1, iterations=int(max(settings.iterations, 10)),
                                timeout_s=float(settings.timeout_s), airfoil_name=summary.name,
                                vacc=float(settings.vacc) if settings.vacc > 0 else None,
                            )
                            new_id = db.save_polar(
                                self._conn, aid, res.polar.name, res.polar.points,
                                source="xfoil", polar_type=1, reynolds=req.reynolds,
                                mach=float(settings.mach), ncrit=float(settings.ncrit),
                                note=f"Auto-computed for Type 2 drawing ({req.alpha_start:g}..{req.alpha_end:g} step {req.alpha_step:g})",
                                is_custom=True, created_utc=res.polar.created_utc,
                            )
                            polar_ids.append(int(new_id))
                        except Exception as exc:  # noqa: BLE001
                            failures.append(f"{summary.name}: {exc}")
                finally:
                    QApplication.restoreOverrideCursor()
                if failures:
                    QMessageBox.warning(
                        self, "Re-compute polars",
                        "Some polars could not be computed:\n" + "\n".join(failures),
                    )

        if missing_ids and not req.recompute:
            missing_names = []
            for aid in missing_ids:
                s = db.get_airfoil(self._conn, aid)
                missing_names.append(s.name if s else str(aid))
            if polar_ids:
                QMessageBox.information(
                    self, "Type 2 polars",
                    f"No polar at Re {req.reynolds:,.0f} for: {', '.join(missing_names)} — skipped.\n"
                    "Enable “Re-compute polars” to compute them with XFoil.",
                )
        if not polar_ids:
            QMessageBox.information(
                self, "Type 2 polars",
                f"No selected airfoil has a polar at Re {req.reynolds:,.0f}.\n"
                "Enable “Re-compute polars” or use Calculate New Polar… first.",
            )
            return
        viewer = PolarViewerDialog(
            self, self._conn,
            self._current.id if self._current is not None else None,
            initial_mode="type2",
            initial_polar_ids=polar_ids,
            alpha_range=(req.alpha_start, req.alpha_end),
            xfoil_exe=xfoil_exe_path(),
            settings_path=xfoil_settings_path(),
        )
        self._show_polar_viewer(viewer)
        self.statusBar().showMessage(
            f"Type 2 polars at Re {req.reynolds:,.0f}: {len(polar_ids)} airfoil(s) plotted", 6000
        )

    def _open_type3_polars(self) -> None:
        """Type 3 workflow: ONE airfoil, selected Reynolds numbers × selected alpha values."""
        if self._conn is None:
            return
        setup = PolarType3Dialog(self, self._conn, self._current.id if self._current is not None else None)
        if setup.exec() != QDialog.DialogCode.Accepted:
            return
        req = setup.request()
        summary = db.get_airfoil(self._conn, req.airfoil_id)
        if summary is None:
            return
        polar_by_re: dict[float, int] = {}
        missing_re: list[float] = []
        for re_val in req.reynolds_list:
            found = db.find_polar_at_re(self._conn, req.airfoil_id, re_val)
            if found is not None:
                polar_by_re[float(re_val)] = int(found.id)
            else:
                missing_re.append(float(re_val))

        failures: list[str] = []
        if missing_re and req.recompute:
            exe = xfoil_exe_path()
            if exe is None:
                QMessageBox.warning(
                    self, "Re-compute polars",
                    "Xfoil.exe was not found; cannot compute the missing polars automatically.",
                )
            else:
                settings = load_xfoil_settings(xfoil_settings_path())
                try:
                    geom = normalized_from_selig(db.load_coordinates(self._conn, req.airfoil_id))
                except Exception as exc:  # noqa: BLE001
                    QMessageBox.warning(self, "Re-compute polars", f"Could not load airfoil coordinates:\n{exc}")
                    geom = None
                if geom is not None:
                    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                    try:
                        for re_val in missing_re:
                            try:
                                self.statusBar().showMessage(
                                    f"Computing XFoil polar for {summary.name} at Re {re_val:,.0f}…"
                                )
                                QApplication.processEvents()
                                res = run_xfoil_polar(
                                    exe, geom,
                                    reynolds=re_val, mach=float(settings.mach), ncrit=float(settings.ncrit),
                                    alpha_start=min(-8.0, min(req.alpha_list)),
                                    alpha_end=max(13.0, max(req.alpha_list)),
                                    alpha_step=0.5, polar_type=1,
                                    iterations=int(max(settings.iterations, 10)),
                                    timeout_s=float(settings.timeout_s), airfoil_name=summary.name,
                                    vacc=float(settings.vacc) if settings.vacc > 0 else None,
                                )
                                new_id = db.save_polar(
                                    self._conn, req.airfoil_id, res.polar.name, res.polar.points,
                                    source="xfoil", polar_type=1, reynolds=re_val,
                                    mach=float(settings.mach), ncrit=float(settings.ncrit),
                                    note="Auto-computed for Type 3 drawing (alpha -8..13 step 0.5)",
                                    is_custom=True, created_utc=res.polar.created_utc,
                                )
                                polar_by_re[re_val] = int(new_id)
                            except Exception as exc:  # noqa: BLE001
                                failures.append(f"Re {re_val:,.0f}: {exc}")
                    finally:
                        QApplication.restoreOverrideCursor()
                    if failures:
                        QMessageBox.warning(
                            self, "Re-compute polars",
                            "Some Reynolds numbers could not be computed:\n" + "\n".join(failures),
                        )

        if missing_re and not req.recompute:
            remaining = [re_val for re_val in missing_re if re_val not in polar_by_re]
            if remaining and polar_by_re:
                QMessageBox.information(
                    self, "Type 3 polars",
                    f"{summary.name} has no polar at Re: {', '.join(f'{r:,.0f}' for r in remaining)} — skipped.\n"
                    "Enable “Re-compute polars” to compute them with XFoil.",
                )
        if not polar_by_re:
            QMessageBox.information(
                self, "Type 3 polars",
                f"{summary.name} has no polar at the selected Reynolds numbers.\n"
                "Enable “Re-compute polars” or use Calculate New Polar… first.",
            )
            return
        viewer = PolarType3ViewerDialog(
            self, self._conn, req.airfoil_id, polar_by_re, req.alpha_list,
            log_x=req.log_x, clip_grid=req.clip_grid,
        )
        self._show_polar_viewer(viewer)
        self.statusBar().showMessage(
            f"Type 3 polars of {summary.name}: {len(polar_by_re)} Re × {len(req.alpha_list)} alpha values", 6000
        )

    def _open_type4_polars(self) -> None:
        """Type 4 workflow: up to 8 free-criteria polars (modifications + turbulators)."""
        if self._conn is None:
            return
        setup = PolarType4Dialog(self, self._conn, self._current.id if self._current is not None else None)
        if setup.exec() != QDialog.DialogCode.Accepted:
            return
        req = setup.request()
        row_numbers = list(req.rows) if len(req.rows) == len(req.plans) else list(range(1, len(req.plans) + 1))

        exe = xfoil_exe_path()
        settings = load_xfoil_settings(xfoil_settings_path())
        # Modified sections / turbulators converge more slowly than plain airfoils.
        iterations = int(max(settings.iterations, 80))
        mach = float(settings.mach)
        ncrit = float(settings.ncrit)
        vacc = float(settings.vacc) if settings.vacc > 0 else None
        cache = getattr(self, "_type4_cache", None)
        if cache is None:
            cache = {}
            self._type4_cache = cache

        entries: list[Type4PlotEntry] = []
        failures: list[str] = []
        for row, plan in zip(row_numbers, req.plans):
            label = f"Polar N.{row}"
            summary = db.get_airfoil(self._conn, plan.airfoil_id)
            if summary is None:
                failures.append(f"{label}: airfoil not found")
                continue
            desc_base = f"{summary.name} at {plan.reynolds:,.0f} Re{type4_plan_suffix(plan)}"
            color = TYPE4_COLORS[(row - 1) % len(TYPE4_COLORS)]
            try:
                # 1. Plain row (no turbulator/modification, no re-elaboration): reuse the DB polar.
                if not plan.has_modifications and not req.re_elaborate:
                    found = db.find_polar_at_re(self._conn, plan.airfoil_id, plan.reynolds)
                    if found is not None:
                        loaded = db.load_polar(self._conn, int(found.id))
                        if loaded is not None and loaded.points:
                            entries.append(Type4PlotEntry(
                                label=label, color=color, polar=loaded,
                                description=desc_base + " [database]",
                                airfoil_id=int(plan.airfoil_id), reynolds=float(plan.reynolds),
                            ))
                            continue

                # 2. Compute with XFoil (modified/turbulator rows, or re-elaboration requested).
                if exe is None:
                    raise RuntimeError("Xfoil.exe was not found")
                geom = normalized_from_selig(db.load_coordinates(self._conn, plan.airfoil_id))
                modified = apply_type4_modifications(
                    geom,
                    thickness_pct=plan.mod_thickness_pct,
                    thickness_pos_pct=plan.mod_thickness_pos_pct,
                    camber_pct=plan.mod_camber_pct,
                    camber_pos_pct=plan.mod_camber_pos_pct,
                    le_radius_pct=plan.mod_le_radius_pct,
                    le_blend_pct=plan.mod_le_blend_pct,
                    te_thickness_pct=plan.mod_te_thickness_pct,
                    te_blend_pct=plan.mod_te_blend_pct,
                    flap_deg=plan.mod_flap_deg,
                    flap_hinge_pct=plan.mod_flap_hinge_pct,
                )
                geom_hash = hashlib.sha1(
                    np.asarray(modified.selig, dtype=np.float64).round(8).tobytes()
                ).hexdigest()
                key = (
                    geom_hash, round(float(plan.reynolds), 6),
                    plan.xtr_top(), plan.xtr_bottom(),
                    round(req.alpha_start, 6), round(req.alpha_end, 6), round(req.alpha_step, 6),
                    round(mach, 6), round(ncrit, 6), vacc, iterations,
                )
                polar = None if req.re_elaborate else cache.get(key)
                if polar is None:
                    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                    try:
                        self.statusBar().showMessage(
                            f"Computing {label}: {summary.name} at Re {plan.reynolds:,.0f}…"
                        )
                        QApplication.processEvents()
                        res = run_xfoil_polar(
                            exe, modified,
                            reynolds=float(plan.reynolds), mach=mach, ncrit=ncrit,
                            alpha_start=req.alpha_start, alpha_end=req.alpha_end,
                            alpha_step=req.alpha_step, polar_type=1,
                            iterations=iterations, timeout_s=float(settings.timeout_s),
                            airfoil_name=f"{summary.name} ({label})",
                            vacc=vacc,
                            xtr_top=plan.xtr_top(), xtr_bottom=plan.xtr_bottom(),
                        )
                    finally:
                        QApplication.restoreOverrideCursor()
                    polar = res.polar
                    cache[key] = polar
                entries.append(Type4PlotEntry(
                    label=label, color=color, polar=polar,
                    description=desc_base + " [XFoil]",
                    airfoil_id=int(plan.airfoil_id), reynolds=float(plan.reynolds),
                ))
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{label} ({summary.name}): {exc}")

        if failures:
            QMessageBox.warning(
                self, "Type 4 polars",
                "Some polars could not be computed and were skipped:\n" + "\n".join(failures),
            )
        if not entries:
            QMessageBox.information(
                self, "Type 4 polars",
                "No polar could be drawn.\nCheck the selected rows, the Reynolds numbers and the XFoil settings.",
            )
            return
        viewer = PolarType4ViewerDialog(
            self, self._conn, entries,
            alpha_range=(req.alpha_start, req.alpha_end),
            clip_grid=req.clip_grid,
        )
        self._show_polar_viewer(viewer)
        self.statusBar().showMessage(
            f"Type 4 advanced polars: {len(entries)} polar(s) drawn "
            f"(alpha {req.alpha_start:g}..{req.alpha_end:g} step {req.alpha_step:g})",
            6000,
        )

    def _forget_polar_viewer(self, dialog) -> None:
        viewers = getattr(self, "_polar_viewers", [])
        if dialog in viewers:
            viewers.remove(dialog)

    def _open_cp_dialog(self) -> None:
        if self._conn is None:
            return
        if self._current is None:
            QMessageBox.information(
                self, "Pressure coefficient Cp", "Select an airfoil first to draw its Cp distribution."
            )
            return
        try:
            coords = db.load_coordinates(self._conn, self._current.id)
            geom = normalized_from_selig(coords)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Pressure coefficient Cp", f"Could not load airfoil coordinates:\n{exc}")
            return
        dialog = CpDialog(
            self, self._conn, self._current.id, geom,
            xfoil_exe=xfoil_exe_path(),
            settings=load_xfoil_settings(xfoil_settings_path()),
        )
        dialog.exec()

    def _open_xfoil_settings(self) -> None:
        dialog = XFoilSettingsDialog(self, xfoil_settings_path())
        dialog.exec()
        self.statusBar().showMessage(f"XFoil settings saved/confirmed: {xfoil_settings_path()}", 5000)

    def _show_about_dialog(self) -> None:
        """Help -> About Foilcraft, showing the branded splash artwork."""
        dlg = QDialog(self)
        dlg.setWindowTitle("About Foilcraft")
        icon_path = resource_path("assets", "branding", "foilcraft.ico")
        if icon_path.exists():
            dlg.setWindowIcon(QIcon(str(icon_path)))
        root = QVBoxLayout(dlg)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(10)

        splash_path = resource_path("assets", "branding", "splash_raw.png")
        if splash_path.exists():
            pix = QPixmap(str(splash_path))
            if not pix.isNull():
                target_w = 620
                target_h = max(1, round(target_w * pix.height() / max(1, pix.width())))
                scaled = pix.scaled(
                    target_w,
                    target_h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                image_label = QLabel(dlg)
                image_label.setPixmap(scaled)
                image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                root.addWidget(image_label)

        title = QLabel("<b>Foilcraft</b>", dlg)
        title_font = QFont(title.font())
        title_font.setPointSize(title_font.pointSize() + 4)
        title_font.setBold(True)
        title.setFont(title_font)
        root.addWidget(title)
        desc = QLabel(
            "Airfoil analysis suite — airfoil database, geometry tools, rib and template CAD, "
            "DXF/PDF export, XFoil polars and interactive charts.",
            dlg,
        )
        desc.setWordWrap(True)
        root.addWidget(desc)
        version = QLabel("Version 1.0.0  ·  Help → About Foilcraft", dlg)
        version.setStyleSheet("color: #667085;")
        root.addWidget(version)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok, dlg)
        buttons.accepted.connect(dlg.accept)
        root.addWidget(buttons)
        dlg.exec()

    # ------------------------------------------------------------ rib action --
    def _on_rib_clicked(self) -> None:
        if self._current is not None:
            self.begin_rib_designer(self._current)
        else:
            self.statusBar().showMessage("Select an airfoil first.", 5000)

    def begin_rib_designer(self, airfoil: db.AirfoilSummary) -> None:
        """Open the Phase 3B Ribs-templates designer for the selected airfoil."""
        self.ribDesignerRequested.emit(airfoil.id)
        if self._conn is None:
            return
        try:
            coords = db.load_coordinates(self._conn, airfoil.id)
            geom = normalized_from_selig(coords)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(
                self, "Rib Designer", f"Could not load coordinates for {airfoil.name!r}:\n{exc}"
            )
            return
        dialog = RibDesignerDialog(
            self, airfoil.name, geom, note=airfoil.note or ""
        )
        dialog.exec()
        self.statusBar().showMessage(
            f"Rib/template designer closed for “{airfoil.name}”", 5000
        )

    # --------------------------------------------------------------- cleanup --
    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        # Close any modeless polar viewers (and their popped-out chart windows) first.
        for dialog in list(getattr(self, "_polar_viewers", [])):
            try:
                dialog.close()
            except Exception:  # noqa: BLE001
                pass
        self._polar_viewers = []
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None
        super().closeEvent(event)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Foilcraft — Airfoils management")
    ap.add_argument("--db", type=Path, default=db.DEFAULT_DB_PATH, help="SQLite airfoil database path")
    # Hidden packaging/CI helpers: launch the real GUI, record a JSON report and exit.
    ap.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--smoke-report", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--smoke-delay-ms", type=int, default=1800, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def _write_smoke_report(window: "MainWindow", path: Path | None) -> None:
    report: dict[str, object] = {
        "frozen": bool(getattr(sys, "frozen", False)),
        "executable": sys.executable,
        "app_dir": str(PROJECT_ROOT),
        "db_path": str(window.db_path),
        "xfoil_path": str(xfoil_exe_path() or ""),
        "xfoil_found": xfoil_exe_path() is not None,
        "airfoils": len(window._all_airfoils),
        "polars": None,
        "current": window._current.name if window._current else None,
        "preview_ok": window._current is not None,
        "settings_path": str(xfoil_settings_path()),
    }
    try:
        if window._conn is not None:
            report["polars"] = int(window._conn.execute("SELECT COUNT(*) FROM polars").fetchone()[0])
    except Exception:  # noqa: BLE001
        pass
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Foilcraft")
    app.setOrganizationName("Foilcraft")
    _icon_path = resource_path("assets", "branding", "foilcraft.ico")
    if _icon_path.exists():
        app.setWindowIcon(QIcon(str(_icon_path)))
    window = MainWindow(args.db)
    window.show()
    if args.smoke_test:
        def _finish() -> None:
            _write_smoke_report(window, args.smoke_report)
            window.close()
            app.quit()
        QTimer.singleShot(max(200, int(args.smoke_delay_ms)), _finish)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
