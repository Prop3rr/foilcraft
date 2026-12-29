"""Pure rib / template CAD geometry for Phase 3B (Qt-independent).

All coordinates handed to the exporter and preview are in **millimetres**
(metric CAD standard).  Airfoil input is a :class:`src.geometry.NormalizedAirfoil`
(unit chord, y up); it is scaled by ``chord_mm`` here.

Main entry points
-----------------
* :func:`build_rib_layout` – resolve settings into all drawing geometry
* :func:`export_rib_dxf`   – R12 / R2000 DXF on the eight standard layers
* :func:`compute_page_tiles` / :func:`export_rib_pdf` – 1:1 multi-page A4/Letter tiling
* :func:`save_rib_preset` / :func:`load_rib_preset` – JSON rib presets
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.geometry import NormalizedAirfoil

__all__ = [
    "LAYER_NAMES",
    "LE_SHAPES",
    "SPAR_SHAPES",
    "BUILDING_TYPES",
    "PAGE_SIZES_MM",
    "PrimarySpar",
    "Spar",
    "RibComponents",
    "LighteningHole",
    "BuildingTabs",
    "TemplateSettings",
    "RibSettings",
    "SparGeometry",
    "CircleGeometry",
    "StationLine",
    "TemplateGeometry",
    "RibLayout",
    "PageTile",
    "default_rib_settings",
    "build_rib_layout",
    "ensure_closed",
    "station_tick_segments",
    "STATION_TICK_MM",
    "export_rib_dxf",
    "compute_page_tiles",
    "export_rib_pdf",
    "print_pdf_file",
    "rib_settings_to_dict",
    "rib_settings_from_dict",
    "save_rib_preset",
    "load_rib_preset",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
LAYER_NAMES = [
    "AIRFOIL_OUTER",
    "RIB_SKIN_CUT",
    "LE_TE_STOCK",
    "SPARS",
    "LIGHTENING_HOLES",
    "BUILDING_TABS",
    "FOAM_TEMPLATE",
    "CHORD_AND_TEXT",
]
LAYER_COLORS = {
    "AIRFOIL_OUTER": 5,       # blue
    "RIB_SKIN_CUT": 1,        # red
    "LE_TE_STOCK": 8,         # grey
    "SPARS": 30,              # orange
    "LIGHTENING_HOLES": 3,    # green
    "BUILDING_TABS": 6,       # magenta
    "FOAM_TEMPLATE": 4,       # cyan
    "CHORD_AND_TEXT": 7,      # white/black
}
LE_SHAPES = ("Rectangular", "Shaped / Rounded", "Triangular")
SPAR_SHAPES = ("Square", "Circular")
BUILDING_TYPES = ("Supported by two tabs", "Full bottom jig")
PAGE_SIZES_MM = {"A4": (210.0, 297.0), "Letter": (215.9, 279.4)}
#: Length of the short station tick marks drawn at the upper/lower surfaces.
STATION_TICK_MM = 5.0


# --------------------------------------------------------------------------- #
# Settings dataclasses (serialisable to JSON presets)
# --------------------------------------------------------------------------- #
@dataclass
class PrimarySpar:
    side: str = "upper"            # "upper" | "lower"
    station: str = "fixed"         # "fixed" | "max_thickness" | "highest" | "lowest"
    x_pct: float = 25.0            # used when station == "fixed"
    draw: bool = False
    width_mm: float = 5.00
    height_mm: float = 5.00
    align: bool = True
    label: str = ""


@dataclass
class Spar:
    draw: bool = False
    x_pct: float = 10.0
    y_pct: float = 100.0           # 100 = upper skin, 0 = lower skin / mean line %
    width_mm: float = 8.00
    height_mm: float = 8.00
    shape: str = "Square"          # "Square" | "Circular"
    align: bool = True


@dataclass
class RibComponents:
    draw_leading_edge: bool = False
    wle_mm: float = 10.00
    hle_mm: float = 10.00
    le_shape: str = "Rectangular"
    draw_trailing_edge: bool = False
    wte_mm: float = 30.00
    primary_spars: list[PrimarySpar] = field(default_factory=list)
    extra_spars: list[Spar] = field(default_factory=list)


@dataclass
class LighteningHole:
    draw: bool = False
    diameter_pct: float = 60.00    # % of local rib thickness at X
    x_pct: float = 10.00           # % of chord
    y_pct: float = 50.00           # % between lower (0) and upper (100) skin


@dataclass
class BuildingTabs:
    draw: bool = False
    building_type: str = "Supported by two tabs"
    wl_pct: float = 10.00
    dl_pct: float = 5.00
    wt_pct: float = 10.00
    dt_pct: float = 5.00
    h_mm: float = 10.00
    incidence_deg: float = 0.00


@dataclass
class TemplateSettings:
    draw: bool = False
    w1_mm: float = 20.00           # LE lead-in
    w2_mm: float = 20.00           # TE lead-out
    h_mm: float = 30.00            # base block height
    alpha_deg: float = 0.00        # base angle tilt
    station_lines: int = 10        # numbered tick stations 0..N


@dataclass
class RibSettings:
    airfoil_name: str = ""
    chord_mm: float = 200.00
    draw_skin: bool = True
    upper_skin_mm: float = 1.50
    lower_skin_mm: float = 1.50
    draw_contour: bool = True
    drawing_thickness_mm: float = 0.20
    draw_chord_line: bool = True
    math_interpolation: bool = True
    show_info: bool = True
    components: RibComponents = field(default_factory=RibComponents)
    lightening_holes: list[LighteningHole] = field(default_factory=list)
    building_tabs: BuildingTabs = field(default_factory=BuildingTabs)
    template: TemplateSettings = field(default_factory=TemplateSettings)


def default_primary_spars() -> list[PrimarySpar]:
    """The eight fixed primary-spar slots (25 %, 45 %, max thickness, highest/lowest)."""
    return [
        PrimarySpar("upper", "fixed", 25.0, False, 5.0, 5.0, True, "Draw an upper spar at"),
        PrimarySpar("lower", "fixed", 25.0, False, 5.0, 5.0, True, "Draw a lower spar at"),
        PrimarySpar("upper", "fixed", 45.0, False, 5.0, 5.0, True, "Draw an upper spar at"),
        PrimarySpar("lower", "fixed", 45.0, False, 5.0, 5.0, True, "Draw a lower spar at"),
        PrimarySpar("upper", "max_thickness", 0.0, False, 5.0, 5.0, False, "Draw an upper spar at the rib max thickness"),
        PrimarySpar("lower", "max_thickness", 0.0, False, 5.0, 5.0, False, "Draw a lower spar at the rib max thickness"),
        PrimarySpar("upper", "highest", 0.0, False, 5.0, 5.0, False, "Draw a spar on the highest point of the rib"),
        PrimarySpar("lower", "lowest", 0.0, False, 5.0, 5.0, False, "Draw a spar on the lowest point of the rib"),
    ]


def default_extra_spars() -> list[Spar]:
    """Twenty "More spars" rows: upper/lower pairs at 10, 17.5, ... 77.5 % chord."""
    rows: list[Spar] = []
    for k in range(10):
        x = 10.0 + 7.5 * k
        rows.append(Spar(False, x, 100.0, 8.0, 8.0, "Square", True))
        rows.append(Spar(False, x, 0.0, 8.0, 8.0, "Square", True))
    return rows


def default_lightening_holes() -> list[LighteningHole]:
    """Seven holes at X = 10..70 %, diameter 60 % of local thickness, Y = 50 %."""
    return [LighteningHole(False, 60.0, 10.0 + 10.0 * k, 50.0) for k in range(7)]


def default_rib_settings(airfoil_name: str = "") -> RibSettings:
    return RibSettings(
        airfoil_name=airfoil_name,
        components=RibComponents(
            primary_spars=default_primary_spars(),
            extra_spars=default_extra_spars(),
        ),
        lightening_holes=default_lightening_holes(),
    )


# --------------------------------------------------------------------------- #
# Resolved output dataclasses
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SparGeometry:
    label: str
    source: str                     # "primary" | "extra"
    shape: str                      # "Square" | "Circular"
    x_pct: float
    y_pct: float
    center_mm: tuple[float, float]
    width_mm: float
    height_mm: float
    angle_deg: float
    polygon: np.ndarray | None = None    # closed (5,2) mm for Square
    radius_mm: float | None = None       # for Circular


@dataclass(frozen=True)
class CircleGeometry:
    center_mm: tuple[float, float]
    radius_mm: float
    label: str = ""


@dataclass(frozen=True)
class StationLine:
    index: int
    x_mm: float
    upper_mm: tuple[float, float]
    lower_mm: tuple[float, float]


@dataclass(frozen=True)
class TemplateGeometry:
    polygon: np.ndarray                  # closed polygon (mm)
    top_points: np.ndarray               # lead-in + lower contour + lead-out
    bottom_left: tuple[float, float]
    bottom_right: tuple[float, float]
    station_lines: tuple[StationLine, ...]


@dataclass
class RibLayout:
    airfoil_name: str
    chord_mm: float
    outer_upper: np.ndarray              # (N,2) mm
    outer_lower: np.ndarray              # (N,2) mm
    outer_closed: np.ndarray             # closed contour polygon (mm)
    outer_trimmed: np.ndarray | None    # drawing-only trimmed outer line when a template exists
    inner_upper: np.ndarray | None
    inner_lower: np.ndarray | None
    inner_closed: np.ndarray | None
    draw_outer: bool
    draw_skin: bool
    le_shapes: list[np.ndarray]
    te_shapes: list[np.ndarray]
    spars: list[SparGeometry]
    holes: list[CircleGeometry]
    tab_polygons: list[np.ndarray]
    tab_baseline: tuple[tuple[float, float], tuple[float, float]] | None
    template: TemplateGeometry | None
    chord_line: tuple[tuple[float, float], tuple[float, float]]
    info_lines: list[str]
    station_lines: list[StationLine]
    incidence_deg: float
    draw_chord_line: bool
    show_info: bool
    math_interpolation: bool
    drawing_thickness_mm: float
    bbox: tuple[float, float, float, float]


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def ensure_closed(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Return an (N+1, 2) polygon with the first point repeated at the end."""
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2:
        raise ValueError("polygon needs at least two (x, y) points")
    if not np.allclose(arr[0], arr[-1], atol=1e-12):
        arr = np.vstack([arr, arr[0]])
    return arr


def _rotate_points(points: np.ndarray, angle_deg: float) -> np.ndarray:
    arr = np.asarray(points, dtype=float)
    if abs(angle_deg) < 1e-15:
        return arr.copy()
    a = math.radians(float(angle_deg))
    ca, sa = math.cos(a), math.sin(a)
    return np.column_stack((arr[:, 0] * ca - arr[:, 1] * sa, arr[:, 0] * sa + arr[:, 1] * ca))


def _offset_upper(xy: np.ndarray, thickness_mm: float) -> np.ndarray:
    """Offset an upper surface (LE → TE) inward (downward normal) by thickness_mm."""
    px, py = xy[:, 0], xy[:, 1]
    dx, dy = np.gradient(px), np.gradient(py)
    norm = np.hypot(dx, dy)
    norm = np.where(norm < 1e-12, 1e-12, norm)
    nx, ny = dy / norm, -dx / norm
    return np.column_stack((px + float(thickness_mm) * nx, py + float(thickness_mm) * ny))


def _offset_lower(xy: np.ndarray, thickness_mm: float) -> np.ndarray:
    """Offset a lower surface (LE → TE) inward (upward normal) by thickness_mm."""
    px, py = xy[:, 0], xy[:, 1]
    dx, dy = np.gradient(px), np.gradient(py)
    norm = np.hypot(dx, dy)
    norm = np.where(norm < 1e-12, 1e-12, norm)
    nx, ny = -dy / norm, dx / norm
    return np.column_stack((px + float(thickness_mm) * nx, py + float(thickness_mm) * ny))


def _surface_polyline_mm(geom: NormalizedAirfoil, chord_mm: float) -> tuple[np.ndarray, np.ndarray]:
    x = geom.x * chord_mm
    return np.column_stack((x, geom.y_upper * chord_mm)), np.column_stack((x, geom.y_lower * chord_mm))


def _interp_y(poly: np.ndarray, x_values: np.ndarray) -> np.ndarray:
    """Interpolate a polyline y(x) (sorting by x and averaging duplicate x)."""
    pts = np.asarray(poly, dtype=float)
    order = np.argsort(pts[:, 0], kind="mergesort")
    xs, ys = pts[order, 0], pts[order, 1]
    # Average duplicate x values so np.interp is well defined.
    ux, inv = np.unique(np.round(xs, 12), return_inverse=True)
    if ux.size != xs.size:
        sums = np.zeros_like(ux)
        counts = np.zeros_like(ux)
        np.add.at(sums, inv, ys)
        np.add.at(counts, inv, 1.0)
        ys = sums / np.maximum(counts, 1.0)
        xs = ux
    return np.interp(np.asarray(x_values, dtype=float), xs, ys)


def _le_stock_polygon(
    geom: NormalizedAirfoil,
    chord_mm: float,
    comp: RibComponents,
) -> np.ndarray | None:
    w = float(comp.wle_mm)
    if w <= 0.0:
        return None
    w = min(w, chord_mm)
    shape = comp.le_shape if comp.le_shape in LE_SHAPES else "Rectangular"
    chord_x = geom.x * chord_mm
    yu = geom.y_upper * chord_mm
    yl = geom.y_lower * chord_mm
    if shape == "Rectangular":
        xs = np.linspace(0.0, w, 32)
        return ensure_closed(np.vstack([np.column_stack((xs, np.interp(xs, chord_x, yu))),
                                        np.column_stack((xs[::-1], np.interp(xs[::-1], chord_x, yl)))]))
    h = max(float(comp.hle_mm), 0.0)
    xs = np.linspace(0.0, w, 28)
    mid = 0.5 * (np.interp(xs, chord_x, yu) + np.interp(xs, chord_x, yl))
    if shape == "Shaped / Rounded":
        t = np.linspace(0.0, 1.0, xs.size)
        lift = 0.5 * h * np.sin(0.5 * np.pi * t)
        top = np.column_stack((xs, mid + lift))
        bot = np.column_stack((xs[::-1], (mid - lift)[::-1]))
        return ensure_closed(np.vstack([top, bot]))
    # Triangular: apex at the leading edge, vertical back edge at x = wle.
    mid_w = float(mid[-1])
    pts = np.array([[0.0, float(mid[0])], [w, mid_w + 0.5 * h], [w, mid_w - 0.5 * h]])
    return ensure_closed(pts)


def _te_stock_polygon(geom: NormalizedAirfoil, chord_mm: float, wte_mm: float) -> np.ndarray | None:
    w = float(wte_mm)
    if w <= 0.0:
        return None
    w = min(w, chord_mm)
    x_start = chord_mm - w
    chord_x = geom.x * chord_mm
    yu = geom.y_upper * chord_mm
    yl = geom.y_lower * chord_mm
    xs = np.linspace(x_start, chord_mm, 32)
    top = np.column_stack((xs, np.interp(xs, chord_x, yu)))
    bot = np.column_stack((xs[::-1], np.interp(xs[::-1], chord_x, yl)))
    return ensure_closed(np.vstack([top, bot]))


def _build_spar(
    geom: NormalizedAirfoil,
    chord_mm: float,
    *,
    x_pct: float,
    y_pct: float,
    width_mm: float,
    height_mm: float,
    shape: str,
    align: bool,
    label: str,
    source: str,
    slopes_u: np.ndarray,
    slopes_l: np.ndarray,
) -> SparGeometry | None:
    w, h = float(width_mm), float(height_mm)
    if w <= 0.0 or h <= 0.0:
        return None
    x_pct = float(np.clip(x_pct, 0.0, 100.0))
    y_frac = float(np.clip(y_pct, 0.0, 100.0)) / 100.0
    xn = x_pct / 100.0
    yu = float(np.interp(xn, geom.x, geom.y_upper))
    yl = float(np.interp(xn, geom.x, geom.y_lower))
    yn = yl + y_frac * (yu - yl)
    center = (xn * chord_mm, yn * chord_mm)
    su = float(np.interp(xn, geom.x, slopes_u))
    sl = float(np.interp(xn, geom.x, slopes_l))
    slope = sl + y_frac * (su - sl)
    angle = math.degrees(math.atan(slope)) if align else 0.0
    if str(shape).lower() == "circular":
        return SparGeometry(
            label=label, source=source, shape="Circular", x_pct=x_pct, y_pct=y_pct,
            center_mm=center, width_mm=w, height_mm=h, angle_deg=0.0,
            polygon=None, radius_mm=0.5 * min(w, h),
        )
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    local = np.array([[-0.5 * w, -0.5 * h], [0.5 * w, -0.5 * h], [0.5 * w, 0.5 * h], [-0.5 * w, 0.5 * h]])
    rot = np.column_stack((local[:, 0] * ca - local[:, 1] * sa, local[:, 0] * sa + local[:, 1] * ca))
    poly = ensure_closed(rot + np.asarray(center))
    return SparGeometry(
        label=label, source=source, shape="Square", x_pct=x_pct, y_pct=y_pct,
        center_mm=center, width_mm=w, height_mm=h, angle_deg=angle,
        polygon=poly, radius_mm=None,
    )


def _trim_inner_skin(
    x: np.ndarray, upper_inner: np.ndarray, lower_inner: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Trim inward-offset skin curves where they meet (cross) each other.

    Normal offsetting of a closed airfoil produces crossing tails near the
    leading and trailing edges.  The standard drawing trims the skin
    lines at their intersections: the result starts and ends where the upper
    and lower inner curves meet, so the inner skin cut is a clean closed loop.
    """
    diff = upper_inner[:, 1] - lower_inner[:, 1]
    valid = diff >= -1e-12
    n = valid.size
    if not valid.any():
        return None, None
    # Longest contiguous valid run (upper inner on/above lower inner).
    best_start, best_end = 0, -1
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and valid[j + 1]:
            j += 1
        if (j - i) > (best_end - best_start):
            best_start, best_end = i, j
        i = j + 1
    i0, i1 = best_start, best_end
    if i1 <= i0:
        return None, None

    def _cross(a: int, b: int) -> tuple[float, float] | None:
        # Linear intersection of the two inner curves between grid indices a,b.
        d0, d1 = float(diff[a]), float(diff[b])
        denom = d1 - d0
        if abs(denom) < 1e-15:
            return None
        t = -d0 / denom
        t = min(max(t, 0.0), 1.0)
        px = float(x[a] + t * (x[b] - x[a]))
        pu = float(upper_inner[a, 1] + t * (upper_inner[b, 1] - upper_inner[a, 1]))
        pl = float(lower_inner[a, 1] + t * (lower_inner[b, 1] - lower_inner[a, 1]))
        py = 0.5 * (pu + pl)  # they meet here
        return px, py

    xs: list[float] = []
    yus: list[float] = []
    yls: list[float] = []
    if i0 > 0:
        c = _cross(i0 - 1, i0)
        if c is not None:
            xs.append(c[0]); yus.append(c[1]); yls.append(c[1])
    for k in range(i0, i1 + 1):
        xs.append(float(x[k])); yus.append(float(upper_inner[k, 1])); yls.append(float(lower_inner[k, 1]))
    if i1 < n - 1:
        c = _cross(i1, i1 + 1)
        if c is not None:
            xs.append(c[0]); yus.append(c[1]); yls.append(c[1])
    if len(xs) < 2:
        return None, None
    xs_arr = np.asarray(xs, dtype=float)
    return (
        np.column_stack((xs_arr, np.asarray(yus, dtype=float))),
        np.column_stack((xs_arr, np.asarray(yls, dtype=float))),
    )


def station_tick_segments(
    line: StationLine, tick_mm: float = STATION_TICK_MM
) -> tuple[tuple[tuple[float, float], tuple[float, float]], tuple[tuple[float, float], tuple[float, float]]]:
    """Short tick segments at the upper and lower surfaces (trimmed station marks).

    Instead of a full chordwise line crossing the whole airfoil/template, each
    station is printed as a short outward tick at the upper surface and a short
    tick at the lower surface (where it meets the template top edge).
    """
    ux, uy = line.upper_mm
    lx, ly = line.lower_mm
    return ((ux, uy), (ux, uy + float(tick_mm))), ((lx, ly), (lx, ly - float(tick_mm)))


def _station_lines(geom: NormalizedAirfoil, chord_mm: float, n: int) -> list[StationLine]:
    n = int(max(0, n))
    lines: list[StationLine] = []
    for i in range(n + 1):
        xr = 0.0 if n == 0 else i / n
        yu = float(np.interp(xr, geom.x, geom.y_upper)) * chord_mm
        yl = float(np.interp(xr, geom.x, geom.y_lower)) * chord_mm
        x_mm = xr * chord_mm
        lines.append(StationLine(i, x_mm, (x_mm, yu), (x_mm, yl)))
    return lines


def _build_template(geom: NormalizedAirfoil, chord_mm: float, t: TemplateSettings) -> TemplateGeometry:
    w1 = max(float(t.w1_mm), 0.0)
    w2 = max(float(t.w2_mm), 0.0)
    h = max(float(t.h_mm), 0.0)
    alpha = float(t.alpha_deg)
    _, lower = _surface_polyline_mm(geom, chord_mm)        # x ascending 0..chord
    y_lo0 = float(lower[0, 1])
    y_lo1 = float(lower[-1, 1])
    top = np.vstack(
        [
            np.array([[-w1, y_lo0]]),
            lower,
            np.array([[chord_mm + w2, y_lo1]]),
        ]
    )
    x_ref = 0.5 * chord_mm
    y_ref = float(_interp_y(lower, np.array([x_ref]))[0])
    # Positive alpha tilts the base line down toward the trailing edge (clockwise).
    slope = math.tan(math.radians(alpha))
    y_bottom = lambda x: y_ref - h - slope * (float(x) - x_ref)  # noqa: E731
    bl = (-w1, y_bottom(-w1))
    br = (chord_mm + w2, y_bottom(chord_mm + w2))
    polygon = ensure_closed(np.vstack([top, np.array([br, bl])]))
    stations = tuple(_station_lines(geom, chord_mm, int(t.station_lines)))
    return TemplateGeometry(
        polygon=polygon,
        top_points=top,
        bottom_left=bl,
        bottom_right=br,
        station_lines=stations,
    )


def _info_lines(
    geom: NormalizedAirfoil,
    settings: RibSettings,
    n_spars: int,
    n_holes: int,
    has_tabs: bool,
    has_template: bool,
) -> list[str]:
    if not settings.show_info:
        return []
    name = (settings.airfoil_name or "Airfoil").strip() or "Airfoil"
    lines = [
        name,
        f"Chord {settings.chord_mm:.2f} mm   Max thickness {geom.max_thickness_pct:.2f}%   "
        f"Max camber {geom.max_camber_pct:.2f}%",
    ]
    if settings.draw_skin:
        lines.append(
            f"Skin upper {settings.upper_skin_mm:.2f} mm / lower {settings.lower_skin_mm:.2f} mm   "
            f"Drawing thickness {settings.drawing_thickness_mm:.2f} mm"
        )
    lines.append(
        f"Spars: {n_spars}   Holes: {n_holes}   Building tabs: {'yes' if has_tabs else 'no'}   "
        f"Foam template: {'yes' if has_template else 'no'}"
    )
    return lines


# --------------------------------------------------------------------------- #
# Main layout builder
# --------------------------------------------------------------------------- #
def build_rib_layout(geom: NormalizedAirfoil, settings: RibSettings) -> RibLayout:
    """Resolve ``settings`` against ``geom`` into a complete mm-scale rib layout."""
    chord = float(settings.chord_mm)
    if not np.isfinite(chord) or chord <= 0.0:
        raise ValueError("chord_mm must be a positive number")

    base_upper, base_lower = _surface_polyline_mm(geom, chord)
    base_outer_closed = ensure_closed(np.vstack([base_upper[::-1], base_lower[1:]]))

    # Skin inner cut contours (inward normal offsets of the outer surfaces).
    base_inner_upper = _offset_upper(base_upper, settings.upper_skin_mm) if settings.draw_skin else None
    base_inner_lower = _offset_lower(base_lower, settings.lower_skin_mm) if settings.draw_skin else None
    base_inner_closed = None
    if base_inner_upper is not None and base_inner_lower is not None:
        # Trim the inward-offset curves where they meet each other (LE/TE tips).
        base_inner_upper, base_inner_lower = _trim_inner_skin(
            geom.x * chord, base_inner_upper, base_inner_lower
        )
        if base_inner_upper is not None and base_inner_lower is not None:
            # upper TE->LE, then lower LE->TE (trimmed curves share their LE/TE endpoints)
            base_inner_closed = ensure_closed(
                np.vstack([base_inner_upper[::-1], base_inner_lower[1:]])
            )

    # LE / TE stock regions (built in the unrotated chord-aligned frame).
    le_shapes: list[np.ndarray] = []
    if settings.components.draw_leading_edge:
        le_poly = _le_stock_polygon(geom, chord, settings.components)
        if le_poly is not None:
            le_shapes.append(le_poly)
    te_shapes: list[np.ndarray] = []
    if settings.components.draw_trailing_edge:
        te_poly = _te_stock_polygon(geom, chord, settings.components.wte_mm)
        if te_poly is not None:
            te_shapes.append(te_poly)

    # Primary + extra spars.
    slopes_u = np.gradient(geom.y_upper, geom.x)
    slopes_l = np.gradient(geom.y_lower, geom.x)
    x_max_t = float(geom.max_thickness_x_pct)
    x_highest = float(geom.x[int(np.argmax(geom.y_upper))] * 100.0)
    x_lowest = float(geom.x[int(np.argmin(geom.y_lower))] * 100.0)
    auto_x = {
        "max_thickness": x_max_t,
        "highest": x_highest,
        "lowest": x_lowest,
    }
    spars: list[SparGeometry] = []
    for idx, ps in enumerate(list(settings.components.primary_spars)[:8]):
        if not ps.draw:
            continue
        x_pct = float(ps.x_pct) if ps.station == "fixed" else auto_x.get(ps.station, float(ps.x_pct))
        sg = _build_spar(
            geom, chord,
            x_pct=x_pct,
            y_pct=100.0 if ps.side == "upper" else 0.0,
            width_mm=ps.width_mm, height_mm=ps.height_mm, shape="Square", align=bool(ps.align),
            label=ps.label or f"Primary spar {idx + 1}", source="primary",
            slopes_u=slopes_u, slopes_l=slopes_l,
        )
        if sg is not None:
            spars.append(sg)
    for idx, es in enumerate(list(settings.components.extra_spars)[:20]):
        if not es.draw:
            continue
        sg = _build_spar(
            geom, chord,
            x_pct=es.x_pct, y_pct=es.y_pct,
            width_mm=es.width_mm, height_mm=es.height_mm, shape=es.shape, align=bool(es.align),
            label=f"Extra spar {idx + 1}", source="extra",
            slopes_u=slopes_u, slopes_l=slopes_l,
        )
        if sg is not None:
            spars.append(sg)

    # Lightening holes.
    holes: list[CircleGeometry] = []
    for idx, hole in enumerate(list(settings.lightening_holes)[:7]):
        if not hole.draw:
            continue
        xn = float(np.clip(hole.x_pct, 0.0, 100.0)) / 100.0
        yu = float(np.interp(xn, geom.x, geom.y_upper))
        yl = float(np.interp(xn, geom.x, geom.y_lower))
        local_t_mm = (yu - yl) * chord
        diameter = float(hole.diameter_pct) / 100.0 * local_t_mm
        if diameter <= 0.0:
            continue
        y_frac = float(np.clip(hole.y_pct, 0.0, 100.0)) / 100.0
        center = (xn * chord, (yl + y_frac * (yu - yl)) * chord)
        holes.append(CircleGeometry(center, 0.5 * diameter, f"Hole {idx + 1}"))

    # Incidence rotation is applied to the rib drawing when building tabs are active.
    tabs_cfg = settings.building_tabs
    incidence = float(tabs_cfg.incidence_deg) if tabs_cfg.draw else 0.0
    if abs(incidence) < 1e-12:
        incidence = 0.0

    outer_upper = base_upper.copy()
    outer_lower = base_lower.copy()
    outer_closed = base_outer_closed.copy()
    inner_upper = base_inner_upper.copy() if base_inner_upper is not None else None
    inner_lower = base_inner_lower.copy() if base_inner_lower is not None else None
    inner_closed = base_inner_closed.copy() if base_inner_closed is not None else None
    if incidence != 0.0:
        outer_upper = _rotate_points(outer_upper, incidence)
        outer_lower = _rotate_points(outer_lower, incidence)
        outer_closed = _rotate_points(outer_closed, incidence)
        if inner_upper is not None:
            inner_upper = _rotate_points(inner_upper, incidence)
        if inner_lower is not None:
            inner_lower = _rotate_points(inner_lower, incidence)
        if inner_closed is not None:
            inner_closed = _rotate_points(inner_closed, incidence)
        le_shapes = [_rotate_points(p, incidence) for p in le_shapes]
        te_shapes = [_rotate_points(p, incidence) for p in te_shapes]
        rotated_spars: list[SparGeometry] = []
        for sg in spars:
            c = _rotate_points(np.array([sg.center_mm]), incidence)[0]
            poly = _rotate_points(sg.polygon, incidence) if sg.polygon is not None else None
            rotated_spars.append(
                SparGeometry(
                    label=sg.label, source=sg.source, shape=sg.shape, x_pct=sg.x_pct,
                    y_pct=sg.y_pct, center_mm=(float(c[0]), float(c[1])),
                    width_mm=sg.width_mm, height_mm=sg.height_mm,
                    angle_deg=sg.angle_deg + incidence, polygon=poly, radius_mm=sg.radius_mm,
                )
            )
        spars = rotated_spars
        rotated_holes: list[CircleGeometry] = []
        for hg in holes:
            c = _rotate_points(np.array([hg.center_mm]), incidence)[0]
            rotated_holes.append(CircleGeometry((float(c[0]), float(c[1])), hg.radius_mm, hg.label))
        holes = rotated_holes

    # Chord line (rotated with the rib when incidence is active).
    chord_line = ((0.0, 0.0), (chord, 0.0))
    if incidence != 0.0:
        p0 = _rotate_points(np.array([[0.0, 0.0]]), incidence)[0]
        p1 = _rotate_points(np.array([[chord, 0.0]]), incidence)[0]
        chord_line = ((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])))

    # Building tabs (horizontal board baseline at y = -h below the LE chord point).
    tab_polygons: list[np.ndarray] = []
    tab_baseline: tuple[tuple[float, float], tuple[float, float]] | None = None
    if tabs_cfg.draw:
        h_tab = float(tabs_cfg.h_mm)
        baseline_y = -h_tab
        # Rotated lower contour sampled by x.
        lx = outer_lower[:, 0]
        ly = outer_lower[:, 1]
        x_lo = float(np.min(lx))
        x_hi = float(np.max(lx))
        pad = 0.04 * chord
        tab_baseline = ((x_lo - pad, baseline_y), (x_hi + pad, baseline_y))
        if tabs_cfg.building_type == "Full bottom jig":
            xs = np.linspace(x_lo, x_hi, 80)
            top = np.column_stack((xs, _interp_y(outer_lower, xs)))
            tab_polygons.append(
                ensure_closed(np.vstack([top, np.array([[x_hi, baseline_y], [x_lo, baseline_y]])]))
            )
        else:
            wl = float(tabs_cfg.wl_pct) / 100.0 * chord
            dl = float(tabs_cfg.dl_pct) / 100.0 * chord
            wt = float(tabs_cfg.wt_pct) / 100.0 * chord
            dt = float(tabs_cfg.dt_pct) / 100.0 * chord
            intervals = [(dl, dl + wl), (chord - dt - wt, chord - dt)]
            for xa, xb in intervals:
                xa = max(xa, x_lo)
                xb = min(xb, x_hi)
                if xb - xa <= 1e-9:
                    continue
                xs = np.linspace(xa, xb, 28)
                top = np.column_stack((xs, _interp_y(outer_lower, xs)))
                tab_polygons.append(
                    ensure_closed(np.vstack([top, np.array([[xb, baseline_y], [xa, baseline_y]])]))
                )

    # Foam-cutting template (built from the chord-aligned airfoil; not rotated by incidence).
    template: TemplateGeometry | None = None
    station_lines: list[StationLine] = []
    outer_trimmed: np.ndarray | None = None
    if settings.template.draw:
        template = _build_template(geom, chord, settings.template)
        station_lines = list(template.station_lines)
        # Drawing trim: the template's top edge IS the lower airfoil contour, so the
        # outer airfoil line is trimmed where it meets the template (upper contour only;
        # no doubled lower-contour line in preview/print/PDF).
        outer_trimmed = outer_upper[::-1].copy()

    n_tabs = len(tab_polygons)
    info_lines = _info_lines(
        geom, settings, len(spars), len(holes), n_tabs > 0, template is not None
    )

    # Bounding box over every drawn entity (mm).
    pts: list[np.ndarray] = []
    if settings.draw_contour or settings.draw_skin:
        pts.append(outer_upper)
        pts.append(outer_lower)
    for poly in ([inner_closed] if inner_closed is not None else []):
        pts.append(poly)
    pts.extend(le_shapes)
    pts.extend(te_shapes)
    for sg in spars:
        if sg.polygon is not None:
            pts.append(sg.polygon)
        elif sg.radius_mm is not None:
            cx, cy = sg.center_mm
            r = sg.radius_mm
            pts.append(np.array([[cx - r, cy - r], [cx + r, cy + r]]))
    for hg in holes:
        cx, cy = hg.center_mm
        r = hg.radius_mm
        pts.append(np.array([[cx - r, cy - r], [cx + r, cy + r]]))
    pts.extend(tab_polygons)
    if tab_baseline is not None:
        pts.append(np.asarray(tab_baseline))
    if template is not None:
        pts.append(template.polygon)
    if settings.draw_chord_line:
        pts.append(np.asarray(chord_line))
    if not pts:
        bbox = (0.0, 0.0, chord, 1.0)
    else:
        allp = np.vstack([np.asarray(p, dtype=float).reshape(-1, 2) for p in pts if len(p)])
        bbox = (
            float(allp[:, 0].min()), float(allp[:, 1].min()),
            float(allp[:, 0].max()), float(allp[:, 1].max()),
        )

    return RibLayout(
        airfoil_name=settings.airfoil_name,
        chord_mm=chord,
        outer_upper=outer_upper,
        outer_lower=outer_lower,
        outer_closed=outer_closed,
        outer_trimmed=outer_trimmed,
        inner_upper=inner_upper,
        inner_lower=inner_lower,
        inner_closed=inner_closed,
        draw_outer=bool(settings.draw_contour),
        draw_skin=bool(settings.draw_skin),
        le_shapes=le_shapes,
        te_shapes=te_shapes,
        spars=spars,
        holes=holes,
        tab_polygons=tab_polygons,
        tab_baseline=tab_baseline,
        template=template,
        chord_line=chord_line,
        info_lines=info_lines,
        station_lines=station_lines,
        incidence_deg=incidence,
        draw_chord_line=bool(settings.draw_chord_line),
        show_info=bool(settings.show_info),
        math_interpolation=bool(settings.math_interpolation),
        drawing_thickness_mm=float(settings.drawing_thickness_mm),
        bbox=bbox,
    )


# --------------------------------------------------------------------------- #
# Preset (JSON) serialisation
# --------------------------------------------------------------------------- #
def rib_settings_to_dict(settings: RibSettings) -> dict[str, Any]:
    return asdict(settings)


def _num(value: Any, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float(default)
    return v if np.isfinite(v) else float(default)


def _bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(default)


def _choice(value: Any, choices: Sequence[str], default: str) -> str:
    text = str(value).strip() if value is not None else ""
    for c in choices:
        if text.lower() == c.lower():
            return c
    return default


def rib_settings_from_dict(data: Mapping[str, Any] | None) -> RibSettings:
    """Build :class:`RibSettings` from a preset dict, filling missing keys with defaults."""
    defaults = default_rib_settings()
    if not isinstance(data, Mapping):
        return defaults
    s = defaults
    s.airfoil_name = str(data.get("airfoil_name", s.airfoil_name) or "")
    s.chord_mm = max(_num(data.get("chord_mm"), s.chord_mm), 0.1)
    s.draw_skin = _bool(data.get("draw_skin"), s.draw_skin)
    s.upper_skin_mm = max(_num(data.get("upper_skin_mm"), s.upper_skin_mm), 0.0)
    s.lower_skin_mm = max(_num(data.get("lower_skin_mm"), s.lower_skin_mm), 0.0)
    s.draw_contour = _bool(data.get("draw_contour"), s.draw_contour)
    s.drawing_thickness_mm = max(_num(data.get("drawing_thickness_mm"), s.drawing_thickness_mm), 0.01)
    s.draw_chord_line = _bool(data.get("draw_chord_line"), s.draw_chord_line)
    s.math_interpolation = _bool(data.get("math_interpolation"), s.math_interpolation)
    s.show_info = _bool(data.get("show_info"), s.show_info)

    cdata = data.get("components") if isinstance(data.get("components"), Mapping) else {}
    comp_defaults = RibComponents(primary_spars=default_primary_spars(), extra_spars=default_extra_spars())
    comp = RibComponents(
        draw_leading_edge=_bool(cdata.get("draw_leading_edge"), comp_defaults.draw_leading_edge),
        wle_mm=max(_num(cdata.get("wle_mm"), comp_defaults.wle_mm), 0.0),
        hle_mm=max(_num(cdata.get("hle_mm"), comp_defaults.hle_mm), 0.0),
        le_shape=_choice(cdata.get("le_shape"), LE_SHAPES, comp_defaults.le_shape),
        draw_trailing_edge=_bool(cdata.get("draw_trailing_edge"), comp_defaults.draw_trailing_edge),
        wte_mm=max(_num(cdata.get("wte_mm"), comp_defaults.wte_mm), 0.0),
        primary_spars=default_primary_spars(),
        extra_spars=default_extra_spars(),
    )
    raw_primary = cdata.get("primary_spars")
    if isinstance(raw_primary, list):
        for i in range(min(8, len(raw_primary))):
            item = raw_primary[i] if isinstance(raw_primary[i], Mapping) else {}
            base = comp.primary_spars[i]
            comp.primary_spars[i] = PrimarySpar(
                side=base.side,
                station=base.station,
                x_pct=max(_num(item.get("x_pct"), base.x_pct), 0.0),
                draw=_bool(item.get("draw"), base.draw),
                width_mm=max(_num(item.get("width_mm"), base.width_mm), 0.0),
                height_mm=max(_num(item.get("height_mm"), base.height_mm), 0.0),
                align=_bool(item.get("align"), base.align),
                label=base.label,
            )
    raw_extra = cdata.get("extra_spars")
    if isinstance(raw_extra, list):
        for i in range(min(20, len(raw_extra))):
            item = raw_extra[i] if isinstance(raw_extra[i], Mapping) else {}
            base = comp.extra_spars[i]
            comp.extra_spars[i] = Spar(
                draw=_bool(item.get("draw"), base.draw),
                x_pct=float(np.clip(_num(item.get("x_pct"), base.x_pct), 0.0, 100.0)),
                y_pct=float(np.clip(_num(item.get("y_pct"), base.y_pct), 0.0, 100.0)),
                width_mm=max(_num(item.get("width_mm"), base.width_mm), 0.0),
                height_mm=max(_num(item.get("height_mm"), base.height_mm), 0.0),
                shape=_choice(item.get("shape"), SPAR_SHAPES, base.shape),
                align=_bool(item.get("align"), base.align),
            )
    s.components = comp

    raw_holes = data.get("lightening_holes")
    holes = default_lightening_holes()
    if isinstance(raw_holes, list):
        for i in range(min(7, len(raw_holes))):
            item = raw_holes[i] if isinstance(raw_holes[i], Mapping) else {}
            base = holes[i]
            holes[i] = LighteningHole(
                draw=_bool(item.get("draw"), base.draw),
                diameter_pct=float(np.clip(_num(item.get("diameter_pct"), base.diameter_pct), 0.0, 100.0)),
                x_pct=float(np.clip(_num(item.get("x_pct"), base.x_pct), 0.0, 100.0)),
                y_pct=float(np.clip(_num(item.get("y_pct"), base.y_pct), 0.0, 100.0)),
            )
    s.lightening_holes = holes

    tdata = data.get("building_tabs") if isinstance(data.get("building_tabs"), Mapping) else {}
    tb = BuildingTabs()
    s.building_tabs = BuildingTabs(
        draw=_bool(tdata.get("draw"), tb.draw),
        building_type=_choice(tdata.get("building_type"), BUILDING_TYPES, tb.building_type),
        wl_pct=max(_num(tdata.get("wl_pct"), tb.wl_pct), 0.0),
        dl_pct=max(_num(tdata.get("dl_pct"), tb.dl_pct), 0.0),
        wt_pct=max(_num(tdata.get("wt_pct"), tb.wt_pct), 0.0),
        dt_pct=max(_num(tdata.get("dt_pct"), tb.dt_pct), 0.0),
        h_mm=max(_num(tdata.get("h_mm"), tb.h_mm), 0.0),
        incidence_deg=_num(tdata.get("incidence_deg"), tb.incidence_deg),
    )

    fdata = data.get("template") if isinstance(data.get("template"), Mapping) else {}
    tf = TemplateSettings()
    s.template = TemplateSettings(
        draw=_bool(fdata.get("draw"), tf.draw),
        w1_mm=max(_num(fdata.get("w1_mm"), tf.w1_mm), 0.0),
        w2_mm=max(_num(fdata.get("w2_mm"), tf.w2_mm), 0.0),
        h_mm=max(_num(fdata.get("h_mm"), tf.h_mm), 0.0),
        alpha_deg=_num(fdata.get("alpha_deg"), tf.alpha_deg),
        station_lines=int(np.clip(_num(fdata.get("station_lines"), tf.station_lines), 0, 60)),
    )
    return s


def save_rib_preset(path: str | Path, settings: RibSettings) -> Path:
    """Write rib settings to a JSON preset file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rib_settings_to_dict(settings), indent=2), encoding="utf-8")
    return p


def load_rib_preset(path: str | Path) -> RibSettings:
    """Load rib settings from a JSON preset file (missing keys use defaults)."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("rib preset JSON root must be an object")
    return rib_settings_from_dict(data)


# --------------------------------------------------------------------------- #
# DXF export (R12 / R2000), true mm
# --------------------------------------------------------------------------- #
def _dxf_version_name(version: str) -> str:
    v = str(version).strip().upper()
    if v in ("R12", "AC1009", "12"):
        return "R12"
    if v in ("R2000", "AC1015", "2000"):
        return "R2000"
    raise ValueError(f"unsupported DXF version: {version!r} (use 'R12' or 'R2000')")


def export_rib_dxf(
    path: str | Path,
    layout: RibLayout,
    *,
    version: str = "R2000",
    text_height_mm: float = 3.5,
) -> Path:
    """Export the rib/template layout as a true-mm DXF on the eight standard layers.

    ``R2000`` uses closed ``LWPOLYLINE`` entities; ``R12`` uses closed 2-D
    ``POLYLINE`` entities (LWPOLYLINE does not exist in R12). Circles always use
    ``CIRCLE`` entities.  Text/chord line go to ``CHORD_AND_TEXT``.
    """
    import ezdxf

    ver = _dxf_version_name(version)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = ezdxf.new(ver, setup=True)
    doc.header["$INSUNITS"] = 4        # millimetres
    doc.header["$MEASUREMENT"] = 1     # metric
    for name in LAYER_NAMES:
        if name not in doc.layers:
            doc.layers.add(name, color=LAYER_COLORS.get(name, 7))
    msp = doc.modelspace()

    def add_poly(pts: np.ndarray, layer: str, *, closed: bool = True):
        arr = np.asarray(pts, dtype=float)
        if closed and len(arr) > 1 and np.allclose(arr[0], arr[-1], atol=1e-9):
            arr = arr[:-1]
        coords = [(float(x), float(y)) for x, y in arr]
        if len(coords) < 2:
            return None
        if ver == "R12":
            return msp.add_polyline2d(coords, close=closed, dxfattribs={"layer": layer})
        return msp.add_lwpolyline(coords, close=closed, dxfattribs={"layer": layer})

    def add_circle(center: tuple[float, float], radius: float, layer: str):
        if radius <= 0:
            return None
        return msp.add_circle((float(center[0]), float(center[1])), float(radius), dxfattribs={"layer": layer})

    def add_text(text: str, pos: tuple[float, float], height: float, layer: str = "CHORD_AND_TEXT"):
        if not str(text):
            return None
        entity = msp.add_text(str(text), dxfattribs={"height": float(height), "layer": layer})
        if hasattr(entity, "set_placement"):
            entity.set_placement((float(pos[0]), float(pos[1])))
        else:  # pragma: no cover - R12 fallback
            entity.dxf.insert = (float(pos[0]), float(pos[1]))
        return entity

    # 1. AIRFOIL_OUTER / RIB_SKIN_CUT
    if layout.draw_outer:
        add_poly(layout.outer_closed, "AIRFOIL_OUTER", closed=True)
    if layout.draw_skin and layout.inner_closed is not None:
        add_poly(layout.inner_closed, "RIB_SKIN_CUT", closed=True)
    # 2. LE / TE stock regions
    for poly in layout.le_shapes:
        add_poly(poly, "LE_TE_STOCK", closed=True)
    for poly in layout.te_shapes:
        add_poly(poly, "LE_TE_STOCK", closed=True)
    # 3. SPARS (rectangles / circles)
    for sg in layout.spars:
        if sg.shape == "Circular" and sg.radius_mm is not None:
            add_circle(sg.center_mm, sg.radius_mm, "SPARS")
        elif sg.polygon is not None:
            add_poly(sg.polygon, "SPARS", closed=True)
    # 4. LIGHTENING_HOLES
    for hg in layout.holes:
        add_circle(hg.center_mm, hg.radius_mm, "LIGHTENING_HOLES")
    # 5. BUILDING_TABS + board baseline
    for poly in layout.tab_polygons:
        add_poly(poly, "BUILDING_TABS", closed=True)
    if layout.tab_baseline is not None:
        (x0, y0), (x1, y1) = layout.tab_baseline
        msp.add_line((x0, y0), (x1, y1), dxfattribs={"layer": "BUILDING_TABS"})
    # 6. FOAM_TEMPLATE + station lines
    if layout.template is not None:
        add_poly(layout.template.polygon, "FOAM_TEMPLATE", closed=True)
        for sl in layout.station_lines:
            up_tick, lo_tick = station_tick_segments(sl)
            msp.add_line(up_tick[0], up_tick[1], dxfattribs={"layer": "FOAM_TEMPLATE"})
            msp.add_line(lo_tick[0], lo_tick[1], dxfattribs={"layer": "FOAM_TEMPLATE"})
            add_text(str(sl.index), (up_tick[1][0], up_tick[1][1] + 2.0), text_height_mm * 0.8)
            add_text(str(sl.index), (lo_tick[1][0], lo_tick[1][1] - 2.0 - text_height_mm), text_height_mm * 0.8)
    # 7. CHORD_AND_TEXT
    if layout.draw_chord_line:
        (x0, y0), (x1, y1) = layout.chord_line
        msp.add_line((x0, y0), (x1, y1), dxfattribs={"layer": "CHORD_AND_TEXT"})
    if layout.show_info and layout.info_lines:
        minx, miny, maxx, maxy = layout.bbox
        y = maxy + 6.0 + text_height_mm
        for line in reversed(layout.info_lines):
            add_text(line, (minx, y), text_height_mm, "CHORD_AND_TEXT")
            y += text_height_mm * 1.6

    doc.saveas(str(p))
    return p


# --------------------------------------------------------------------------- #
# 1:1 multi-page PDF tiling + printing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PageTile:
    index: int
    col: int
    row: int
    cols: int
    rows: int
    x0: float
    y0: float
    x1: float
    y1: float
    page_w_mm: float
    page_h_mm: float
    margin_mm: float

    @property
    def content_w_mm(self) -> float:
        return self.page_w_mm - 2.0 * self.margin_mm

    @property
    def content_h_mm(self) -> float:
        return self.page_h_mm - 2.0 * self.margin_mm


def _page_size_mm(page: str) -> tuple[float, float]:
    """Return the portrait ``(width, height)`` in mm for A4 or Letter."""
    key = str(page).strip()
    match = next((k for k in PAGE_SIZES_MM if k.lower() == key.lower()), None)
    if match is None:
        raise ValueError(f"unknown page size: {page!r} (use A4 or Letter)")
    return PAGE_SIZES_MM[match]


def _normalise_orientation(orientation: str | None) -> str:
    text = "auto" if orientation is None else str(orientation).strip().lower()
    if text not in ("auto", "portrait", "landscape"):
        raise ValueError(
            f"unknown page orientation: {orientation!r} (use 'auto', 'portrait' or 'landscape')"
        )
    return text


def _tiles_for_page_size(
    bbox: tuple[float, float, float, float],
    page_w: float,
    page_h: float,
    margin_mm: float,
) -> list[PageTile]:
    """Split ``bbox`` into 1:1 tiles for explicit page dimensions (mm).

    The printable content area is the page minus ``margin_mm`` on every side;
    the header/footer labels written by :func:`export_rib_pdf` live inside the
    top/bottom margins and therefore do not reduce this content rectangle.
    """
    content_w = float(page_w) - 2.0 * float(margin_mm)
    content_h = float(page_h) - 2.0 * float(margin_mm)
    if content_w <= 5.0 or content_h <= 5.0:
        raise ValueError("page margin leaves no printable area")
    minx, miny, maxx, maxy = (float(v) for v in bbox)
    if maxx < minx or maxy < miny:
        raise ValueError("invalid bounding box")
    width = max(maxx - minx, 1e-9)
    height = max(maxy - miny, 1e-9)
    cols = max(1, int(math.ceil(width / content_w - 1e-9)))
    rows = max(1, int(math.ceil(height / content_h - 1e-9)))
    tiles: list[PageTile] = []
    for r in range(rows - 1, -1, -1):
        for c in range(cols):
            x0 = minx + c * content_w
            y0 = miny + r * content_h
            tiles.append(
                PageTile(
                    index=len(tiles) + 1, col=c, row=r, cols=cols, rows=rows,
                    x0=x0, y0=y0, x1=x0 + content_w, y1=y0 + content_h,
                    page_w_mm=float(page_w), page_h_mm=float(page_h),
                    margin_mm=float(margin_mm),
                )
            )
    return tiles


def choose_page_orientation(
    bbox: tuple[float, float, float, float],
    *,
    page: str = "A4",
    margin_mm: float = 10.0,
    orientation: str | None = None,
) -> str:
    """Choose ``'portrait'`` or ``'landscape'`` like an automatic CAD layout.

    * An explicit ``orientation`` (``'portrait'`` / ``'landscape'``) is honoured.
    * ``None`` / ``'auto'`` compares the tiled page count in both orientations
      using the printable area (page minus margins; header/footer sit inside
      the margins).  Landscape is chosen when it needs fewer pages than
      Portrait, which includes the case where a wide rib fits on one landscape
      page while Portrait would split it across multiple pages.  Ties and
      portrait-fitting drawings stay Portrait.
    """
    page_w, page_h = _page_size_mm(page)
    requested = _normalise_orientation(orientation)
    if requested != "auto":
        return requested
    portrait = _tiles_for_page_size(bbox, page_w, page_h, margin_mm)
    landscape = _tiles_for_page_size(bbox, page_h, page_w, margin_mm)
    if len(landscape) < len(portrait):
        return "landscape"
    return "portrait"


def compute_page_tiles(
    bbox: tuple[float, float, float, float],
    *,
    page: str = "A4",
    margin_mm: float = 10.0,
    orientation: str | None = "portrait",
) -> list[PageTile]:
    """Split ``bbox`` into 1:1 printable page tiles (ordered top row first).

    ``orientation`` may be ``'portrait'`` (default), ``'landscape'`` or
    ``'auto'`` (same rule as :func:`choose_page_orientation`).  For landscape
    the tile ``page_w_mm`` / ``page_h_mm`` are swapped (e.g. A4 -> 297 x 210).
    """
    page_w, page_h = _page_size_mm(page)
    chosen = choose_page_orientation(bbox, page=page, margin_mm=margin_mm, orientation=orientation)
    if chosen == "landscape":
        page_w, page_h = page_h, page_w
    return _tiles_for_page_size(bbox, page_w, page_h, margin_mm)


_QT_GUI_APP = None


def _ensure_gui_app():
    """Return the running Qt GUI application, creating an offscreen one if needed.

    In Foilcraft the main ``QApplication`` already exists.  Unit tests (and
    command-line PDF generation) may call :func:`export_rib_pdf` without a GUI,
    in which case a lightweight ``QGuiApplication`` is created so QPdfWriter can
    resolve fonts.  The instance is kept alive in ``_QT_GUI_APP``.
    """
    global _QT_GUI_APP
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QGuiApplication([])
        _QT_GUI_APP = app
    return app


def export_rib_pdf(
    path: str | Path,
    layout: RibLayout,
    *,
    page: str = "A4",
    margin_mm: float = 10.0,
    title: str | None = None,
    orientation: str | None = None,
) -> tuple[Path, list[PageTile]]:
    """Write a 1:1 vector PDF with Qt's QPdfWriter, tiled with crosshairs.

    Page orientation follows an automatic CAD layout: ``orientation=None``
    (or ``"auto"``) compares the tiled page count in Portrait and Landscape
    (printable area = page minus margins; header/footer labels sit inside the
    margins) and picks Landscape whenever it needs fewer pages — e.g. a wide
    rib that fits on one Landscape page but would need two Portrait pages.
    Otherwise Portrait is kept.  Pass ``orientation="portrait"`` or
    ``"landscape"`` to override explicitly.

    All geometry is laid out in millimetres on exact A4 (210 x 297 mm) or
    Letter (215.9 x 279.4 mm) pages at 300 DPI, so printing at 100 % preserves
    the 1:1 scale.  The tiling grid and painter mapping are derived from the
    post-orientation ``writer.pageLayout().paintRectPixels(300)``; drawing
    coordinates are mapped to PDF device pixels: ``px = mm * dpi / 25.4`` and
    the vertical axis is flipped (layout y is up, QPainter y is down).  Stroke
    widths and font sizes are converted from point-based values to device
    pixels at 72 pt/inch.
    """
    from PySide6.QtCore import QMarginsF, QPointF, QRectF, QSizeF, Qt
    from PySide6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontMetricsF,
        QPageLayout,
        QPageSize,
        QPainter,
        QPdfWriter,
        QPen,
        QPolygonF,
    )

    _ensure_gui_app()

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    base_w, base_h = _page_size_mm(page)
    chosen_orientation = choose_page_orientation(
        layout.bbox, page=page, margin_mm=margin_mm, orientation=orientation
    )
    ink = "#111827"
    blue = "#1d4ed8"
    grey = "#6b7280"
    teal = "#0891b2"

    def _color(hex_color: str, alpha: float = 1.0) -> QColor:
        c = QColor(hex_color)
        c.setAlphaF(max(0.0, min(1.0, float(alpha))))
        return c

    writer = QPdfWriter(str(p))
    writer.setResolution(300)
    # QPageSize is defined in portrait orientation; setPageOrientation rotates
    # the page layout, so A4 becomes 297 x 210 mm in Landscape.
    writer.setPageSize(
        QPageSize(
            QSizeF(base_w, base_h),
            QPageSize.Unit.Millimeter,
            f"{base_w:.1f}x{base_h:.1f} mm",
            QPageSize.SizeMatchPolicy.ExactMatch,
        )
    )
    writer.setPageOrientation(
        QPageLayout.Orientation.Landscape
        if chosen_orientation == "landscape"
        else QPageLayout.Orientation.Portrait
    )
    writer.setPageMargins(QMarginsF(0.0, 0.0, 0.0, 0.0), QPageLayout.Unit.Millimeter)
    writer.setTitle(title or layout.airfoil_name or "Rib")
    writer.setCreator("Foilcraft")

    # Post-orientation printable page rectangle (device pixels at 300 DPI).
    # Tiling and painter transforms are derived from this, so they always match
    # the actual PDF page produced by QPdfWriter.
    paint_rect = writer.pageLayout().paintRectPixels(writer.resolution())
    dpi = float(writer.resolution())
    px_origin_x = float(paint_rect.x())
    px_origin_y = float(paint_rect.y())
    page_w_mm = float(paint_rect.width()) * 25.4 / dpi
    page_h_mm = float(paint_rect.height()) * 25.4 / dpi
    tiles = _tiles_for_page_size(layout.bbox, page_w_mm, page_h_mm, margin_mm)

    painter = QPainter()
    if not painter.begin(writer):
        raise OSError(f"Could not create PDF file: {p}")
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        def mm_to_px(v_mm: float) -> float:
            return float(v_mm) * dpi / 25.4

        def pt_to_px(v_pt: float) -> float:
            return float(v_pt) * dpi / 72.0

        for tile in tiles:
            page_w, page_h = tile.page_w_mm, tile.page_h_mm
            m = tile.margin_mm
            dx = m - tile.x0
            dy = m - tile.y0
            if tile.index > 1:
                if not writer.newPage():
                    raise OSError(f"Could not add PDF page {tile.index}: {p}")

            def device_xy(x_mm: float, y_mm: float) -> QPointF:
                # Layout y points up from the page bottom; QPainter y points down.
                return QPointF(
                    px_origin_x + mm_to_px(x_mm),
                    px_origin_y + mm_to_px(page_h - y_mm),
                )

            # Printable content rectangle in device pixels.
            clip_rect = QRectF(
                px_origin_x + mm_to_px(m),
                px_origin_y + mm_to_px(page_h - (m + tile.content_h_mm)),
                mm_to_px(tile.content_w_mm),
                mm_to_px(tile.content_h_mm),
            )
            lw = max(0.35, min(1.6, float(layout.drawing_thickness_mm) * 2.2))

            def _pen(color: str, width_pt: float, dash: str | None = None,
                     alpha: float = 1.0) -> QPen:
                pen = QPen(_color(color, alpha))
                pen.setWidthF(pt_to_px(width_pt))
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                if dash:
                    pen.setStyle(Qt.PenStyle.DashLine)
                return pen

            def draw_text(x_mm: float, y_mm: float, text: str, size_pt: float,
                          color: str, ha: str = "left", va: str = "bottom",
                          clip: bool = False) -> None:
                font = QFont("Arial")
                font.setPointSizeF(float(size_pt))
                fm = QFontMetricsF(font, writer)
                xd = px_origin_x + mm_to_px(x_mm)
                yd = px_origin_y + mm_to_px(page_h - y_mm)
                if ha == "center":
                    xd -= fm.horizontalAdvance(str(text)) / 2.0
                elif ha == "right":
                    xd -= fm.horizontalAdvance(str(text))
                if va == "bottom":
                    baseline = yd - fm.descent()
                elif va == "top":
                    baseline = yd + fm.ascent()
                elif va == "center":
                    baseline = yd + (fm.ascent() - fm.descent()) / 2.0
                else:
                    baseline = yd
                painter.save()
                if clip:
                    painter.setClipRect(clip_rect)
                painter.setFont(font)
                painter.setPen(QPen(_color(color)))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawText(QPointF(xd, baseline), str(text))
                painter.restore()

            def plot_poly(pts: np.ndarray, color: str, width: float = lw, closed: bool = True,
                          fill: str | None = None, alpha: float = 0.18, dash: str | None = None):
                arr = np.asarray(pts, dtype=float)
                if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2:
                    return
                x = arr[:, 0] + dx
                y = arr[:, 1] + dy
                if closed and not np.allclose(arr[0], arr[-1], atol=1e-9):
                    x = np.append(x, x[0])
                    y = np.append(y, y[0])
                poly = QPolygonF([device_xy(float(xi), float(yi)) for xi, yi in zip(x, y)])
                painter.save()
                painter.setClipRect(clip_rect)
                if fill is not None:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QBrush(_color(fill, alpha)))
                    painter.drawPolygon(poly)
                painter.setPen(_pen(color, width, dash=dash))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPolyline(poly)
                painter.restore()

            def plot_line(p0, p1, color: str, width: float = lw, dash: str | None = None):
                painter.save()
                painter.setClipRect(clip_rect)
                painter.setPen(_pen(color, width, dash=dash))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawLine(
                    device_xy(float(p0[0]) + dx, float(p0[1]) + dy),
                    device_xy(float(p1[0]) + dx, float(p1[1]) + dy),
                )
                painter.restore()

            def plot_circle(center, radius, color: str, width: float = lw, fill: str | None = None):
                painter.save()
                painter.setClipRect(clip_rect)
                alpha = 1.0 if fill is None else 0.25
                painter.setPen(_pen(color, width, alpha=alpha))
                if fill is not None:
                    painter.setBrush(QBrush(_color(fill, 0.25)))
                else:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                r_px = mm_to_px(float(radius))
                painter.drawEllipse(
                    device_xy(float(center[0]) + dx, float(center[1]) + dy), r_px, r_px
                )
                painter.restore()

            # ---- draw entities ----
            if layout.draw_skin and layout.inner_closed is not None:
                # skin bands (outer minus inner)
                if layout.inner_upper is not None and layout.inner_lower is not None:
                    up_band = np.vstack([layout.outer_upper, layout.inner_upper[::-1]])
                    lo_band = np.vstack([layout.outer_lower, layout.inner_lower[::-1]])
                    plot_poly(up_band, blue, width=0.1, fill=blue, alpha=0.12)
                    plot_poly(lo_band, blue, width=0.1, fill=blue, alpha=0.12)
                plot_poly(layout.inner_closed, "#d92d20", closed=True)
            if layout.draw_outer:
                if layout.outer_trimmed is not None:
                    # Trimmed at the LE/TE where it meets the foam template top edge.
                    plot_poly(layout.outer_trimmed, ink, closed=False)
                else:
                    plot_poly(layout.outer_closed, ink, closed=True)
            for poly in layout.le_shapes + layout.te_shapes:
                plot_poly(poly, grey, closed=True, fill=grey, alpha=0.25)
            for sg in layout.spars:
                if sg.shape == "Circular" and sg.radius_mm is not None:
                    plot_circle(sg.center_mm, sg.radius_mm, "#b45309", fill="#f59e0b")
                elif sg.polygon is not None:
                    plot_poly(sg.polygon, "#b45309", closed=True, fill="#f59e0b", alpha=0.3)
            for hg in layout.holes:
                plot_circle(hg.center_mm, hg.radius_mm, teal, fill="#67e8f9")
            for poly in layout.tab_polygons:
                plot_poly(poly, "#7c3aed", closed=True, fill="#a78bfa", alpha=0.3)
            if layout.tab_baseline is not None:
                plot_line(layout.tab_baseline[0], layout.tab_baseline[1], "#7c3aed", dash="--")
            if layout.template is not None:
                plot_poly(layout.template.polygon, teal, closed=True, fill="#67e8f9", alpha=0.28)
                for sl in layout.station_lines:
                    # Short station ticks trimmed at the upper/lower surface (no full lines).
                    up_tick, lo_tick = station_tick_segments(sl)
                    plot_line(up_tick[0], up_tick[1], teal, width=0.45)
                    plot_line(lo_tick[0], lo_tick[1], teal, width=0.45)
                    draw_text(up_tick[1][0] + dx, up_tick[1][1] + dy + 1.5, str(sl.index),
                              5.0, teal, ha="center", va="bottom", clip=True)
                    draw_text(lo_tick[1][0] + dx, lo_tick[1][1] + dy - 1.5, str(sl.index),
                              5.0, teal, ha="center", va="top", clip=True)
            if layout.draw_chord_line:
                plot_line(layout.chord_line[0], layout.chord_line[1], grey, width=0.5, dash="--")

            # ---- alignment crosshairs at the four content corners + mid edges ----
            cross = 7.0
            marks = [
                (m, m), (page_w - m, m), (m, page_h - m), (page_w - m, page_h - m),
                (page_w / 2.0, m), (page_w / 2.0, page_h - m),
                (m, page_h / 2.0), (page_w - m, page_h / 2.0),
            ]
            cross_pen = _pen("#b91c1c", 0.5)
            painter.setPen(cross_pen)
            for mx, my in marks:
                painter.drawLine(device_xy(mx - cross, my), device_xy(mx + cross, my))
                painter.drawLine(device_xy(mx, my - cross), device_xy(mx, my + cross))

            # Content border (drawn first in matplotlib z-order, same visible result).
            border_pen = _pen("#d1d5db", 0.3)
            painter.setPen(border_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(clip_rect)

            # ---- header / footer labels (outside the clipped drawing area) ----
            label = title or layout.airfoil_name or "Rib"
            footer = (
                f"{label}  |  1:1 scale (mm)  |  page {tile.index}/{len(tiles)}  "
                f"(col {tile.col + 1}/{tile.cols}, row {tile.rows - tile.row}/{tile.rows})  |  "
                f"{tile.page_w_mm:.1f} x {tile.page_h_mm:.1f} mm  |  align the red crosshairs"
            )
            draw_text(m, 4.0, footer, 5.5, ink, ha="left", va="bottom")
            if layout.show_info and layout.info_lines:
                draw_text(page_w - m, page_h - 4.0, layout.info_lines[0],
                          6.0, ink, ha="right", va="top")
    finally:
        painter.end()
    return p, tiles


def print_pdf_file(path: str | Path) -> None:
    """Send an already-generated PDF to the operating system's default printer/viewer."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"PDF not found: {p}")
    if os.name == "nt":
        try:
            os.startfile(str(p), "print")  # type: ignore[attr-defined]
            return
        except OSError:
            os.startfile(str(p))  # type: ignore[attr-defined]
            return
    for cmd in (["lp", str(p)], ["xdg-open", str(p)]):
        try:
            subprocess.Popen(cmd)
            return
        except OSError:
            continue
    raise RuntimeError("No printing command available on this platform")
