"""Reusable pyqtgraph airfoil preview widget (Qt).

Used by the main window preview, the Import preview dialog and the Process
(modify airfoil) overlay dialog.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QVBoxLayout, QWidget  # noqa: E402

from src.geometry import NormalizedAirfoil  # noqa: E402

PRIMARY_COLOR = "#1d4ed8"
SECONDARY_COLOR = "#98a2b3"
CAMBER_COLOR = "#f79009"
THICKNESS_COLOR = "#d92d20"


def _rgba(color: str, alpha: int) -> tuple[int, int, int, int]:
    from PySide6.QtGui import QColor

    c = QColor(color)
    return (c.red(), c.green(), c.blue(), int(alpha))


class AirfoilPlot(QWidget):
    """Equal-aspect pyqtgraph canvas showing one airfoil (or a base/overlay pair)."""

    def __init__(self, parent: QWidget | None = None, *, min_height: int = 240) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.plot = pg.PlotWidget(background="w")
        self.plot.setAspectLocked(True, ratio=1.0)
        self.plot.showGrid(x=True, y=True, alpha=0.18)
        self.plot.setLabel("bottom", "x / c")
        self.plot.setLabel("left", "y / c")
        self.plot.setMenuEnabled(True)
        self.plot.hideButtons()
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        layout.addWidget(self.plot)
        self.setMinimumHeight(min_height)
        self._legend = None

    # ------------------------------------------------------------------ API --
    def clear(self) -> None:
        if self._legend is not None:
            scene = self._legend.scene()
            if scene is not None:
                scene.removeItem(self._legend)
            self._legend = None
        self.plot.clear()

    def show_airfoil(self, geom: NormalizedAirfoil) -> None:
        """Clear the plot and draw one normalised airfoil with markers."""
        self.clear()
        self._draw(geom, color=PRIMARY_COLOR, fill=True, markers=True, dashed=False)
        self._fit([geom.y_upper, geom.y_lower])

    def show_overlay(self, base: NormalizedAirfoil, modified: NormalizedAirfoil) -> None:
        """Draw the original airfoil (grey dashed) under the modified one (blue)."""
        self.clear()
        self._draw(base, color=SECONDARY_COLOR, fill=False, markers=False, dashed=True, width=1.6, base_z=1)
        self._draw(modified, color=PRIMARY_COLOR, fill=True, markers=True, dashed=False)
        self._fit(
            [base.y_upper, base.y_lower, modified.y_upper, modified.y_lower]
        )

    def show_many(
        self,
        items: list[tuple[NormalizedAirfoil, str, str]],
        *,
        show_fill: bool = False,
    ) -> None:
        """Overlay several airfoils with a colour legend.

        ``items`` is a list of ``(geometry, colour, label)`` tuples.
        """
        self.clear()
        if not items:
            return
        legend = pg.LegendItem(offset=(8, 8))
        legend.setParentItem(self.plot.getViewBox())
        self._legend = legend
        ys: list[np.ndarray] = []
        for geom, color, label in items:
            outline = self._draw(
                geom,
                color=color,
                fill=show_fill,
                markers=False,
                dashed=False,
                width=2.0,
                fill_rgba=(_rgba(color, 35) if show_fill else None),
            )
            legend.addItem(outline, label)
            ys.extend([geom.y_upper, geom.y_lower])
        self._fit(ys)

    # ------------------------------------------------------------ internals --
    def _draw(
        self,
        geom: NormalizedAirfoil,
        *,
        color: str,
        fill: bool,
        markers: bool,
        dashed: bool,
        width: float = 2.2,
        base_z: int = 0,
        fill_rgba: tuple[int, int, int, int] | None = None,
    ):
        pw = self.plot
        grid = geom.x
        y_upper = geom.y_upper
        y_lower = geom.y_lower

        if fill:
            fill_item = pg.FillBetweenItem(
                pg.PlotDataItem(grid, y_lower),
                pg.PlotDataItem(grid, y_upper),
                brush=pg.mkBrush(*(fill_rgba or (56, 132, 199, 70))),
            )
            fill_item.setZValue(base_z + 1)
            pw.addItem(fill_item)

        if fill:
            chord = pg.PlotDataItem(
                [0.0, 1.0],
                [0.0, 0.0],
                pen=pg.mkPen(SECONDARY_COLOR, width=1, style=Qt.PenStyle.DashLine),
            )
            chord.setZValue(base_z + 2)
            pw.addItem(chord)

            camber_line = pg.PlotDataItem(
                grid,
                0.5 * (y_upper + y_lower),
                pen=pg.mkPen(CAMBER_COLOR, width=1.5, style=Qt.PenStyle.DashLine),
            )
            camber_line.setZValue(base_z + 3)
            pw.addItem(camber_line)

        style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
        outline = pg.PlotDataItem(
            geom.selig[:, 0],
            geom.selig[:, 1],
            pen=pg.mkPen(color, width=width, style=style),
        )
        outline.setZValue(base_z + 4)
        pw.addItem(outline)

        if not markers:
            return outline

        # Max-thickness marker: vertical segment joining upper and lower surface.
        xt = geom.max_thickness_x_pct / 100.0
        yt_u = float(np.interp(xt, grid, y_upper))
        yt_l = float(np.interp(xt, grid, y_lower))
        t_line = pg.PlotDataItem(
            [xt, xt], [yt_l, yt_u], pen=pg.mkPen(THICKNESS_COLOR, width=1.5)
        )
        t_line.setZValue(base_z + 5)
        pw.addItem(t_line)
        t_dot = pg.ScatterPlotItem(
            [xt],
            [0.5 * (yt_u + yt_l)],
            symbol="o",
            size=7,
            brush=pg.mkBrush(THICKNESS_COLOR),
            pen=pg.mkPen("#ffffff"),
        )
        t_dot.setZValue(base_z + 6)
        pw.addItem(t_dot)

        # Max-camber marker dot on the mean line.
        xc = geom.max_camber_x_pct / 100.0
        camber = 0.5 * (y_upper + y_lower)
        yc = float(np.interp(xc, grid, camber))
        c_dot = pg.ScatterPlotItem(
            [xc],
            [yc],
            symbol="o",
            size=7,
            brush=pg.mkBrush(CAMBER_COLOR),
            pen=pg.mkPen("#ffffff"),
        )
        c_dot.setZValue(base_z + 6)
        pw.addItem(c_dot)
        return outline

    def _fit(self, surfaces: list[np.ndarray]) -> None:
        all_y = np.concatenate([np.asarray(s, dtype=float) for s in surfaces])
        y_min = float(all_y.min())
        y_max = float(all_y.max())
        span = max(y_max - y_min, 0.12)
        pad_x = 0.04
        pad_y = max(0.06, 0.25 * span)
        # One setRange call: with a locked aspect ratio, separate X/Y calls
        # would let the second override the first.
        self.plot.setRange(
            xRange=(-pad_x, 1.0 + pad_x),
            yRange=(y_min - pad_y, y_max + pad_y),
            padding=0.0,
        )
