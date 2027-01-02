"""Airfoil geometry normalisation, metrics, similarity and modification.

This module is deliberately free of any Qt / database dependency so that all
geometry maths can be unit-tested with pytest.

Legacy airfoil coordinates are stored as two surfaces in percent chord:
``flag 0`` = upper surface (LE -> TE) and ``flag 1`` = lower surface (LE -> TE).
They are normalised here to the standard Selig layout:

    upper TE -> leading edge -> lower TE

with a unit chord, the leading edge at (0, 0), and the chord line rotated so
that the trailing-edge midpoint lies on the x-axis (closed trailing edges
therefore land exactly on (1.0, 0.0)).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from utils.math_utils import PchipInterpolator, savgol_filter, smoothing_spline

__all__ = [
    "DEFAULT_POINTS_PER_SIDE",
    "SYMMETRIC_CAMBER_TOL_PCT",
    "NormalizedAirfoil",
    "AirfoilSignature",
    "SimilarityResult",
    "RoughnessReport",
    "normalize_airfoil",
    "pack_normalized",
    "split_selig",
    "normalized_from_selig",
    "adjust_coordinates",
    "repanel_airfoil",
    "generate_naca4",
    "generate_naca5",
    "airfoil_from_control_points",
    "airfoil_from_thickness_camber",
    "blend_airfoils",
    "combine_upper_lower",
    "combine_thickness_camber",
    "blend_front_rear",
    "blend_upper_lower",
    "blend_shape_camber",
    "roughness_report",
    "smooth_panel_distribution",
    "savgol_smooth_airfoil",
    "spline_smooth_airfoil",
    "smooth_airfoil",
    "set_max_thickness",
    "set_max_camber",
    "set_max_thickness_location",
    "set_max_camber_location",
    "scale_leading_edge_radius",
    "set_trailing_edge_thickness",
    "deflect_flap",
    "apply_type4_modifications",
    "make_signature",
    "signature_from_normalized",
    "signature_from_selig",
    "airfoil_similarity",
    "similarity_percentage",
    "rank_similar_airfoils",
    "scale_thickness",
    "scale_camber",
    "set_trailing_edge_gap",
    "smooth_surfaces",
    "modify_airfoil",
]

DEFAULT_POINTS_PER_SIDE = 100

#: Airfoils whose |max camber| is at or below this many % chord are treated as
#: symmetric by the "Symmetric only" filter.
SYMMETRIC_CAMBER_TOL_PCT = 0.05

Point = Sequence[float]


# --------------------------------------------------------------------------- #
# Core data containers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NormalizedAirfoil:
    """A normalised airfoil and its pre-computed geometric metrics."""

    x: np.ndarray               # cosine-spaced x/c grid, LE -> TE (n_side + 1)
    y_upper: np.ndarray         # upper surface y/c on ``x``
    y_lower: np.ndarray         # lower surface y/c on ``x``
    selig: np.ndarray           # (2 * n_side + 1, 2): upper TE -> LE -> lower TE
    max_thickness_pct: float    # maximum thickness, % of chord
    max_thickness_x_pct: float  # chord station of maximum thickness, % of chord
    max_camber_pct: float       # maximum camber, % of chord
    max_camber_x_pct: float     # chord station of maximum camber, % of chord
    te_gap_pct: float           # trailing-edge gap, % of chord (0 = closed TE)
    min_thickness_pct: float    # minimum local thickness, % of chord


@dataclass(frozen=True)
class AirfoilSignature:
    """Compact representation used by the similarity matcher."""

    grid: np.ndarray            # x/c, LE -> TE, ascending
    upper: np.ndarray           # upper y/c on ``grid``
    lower: np.ndarray           # lower y/c on ``grid``
    max_thickness_pct: float
    max_camber_pct: float


@dataclass(frozen=True)
class SimilarityResult:
    """Geometric distance between two airfoils (lower = more similar)."""

    rmse: float                 # RMS upper/lower surface difference, chord fraction
    thickness_diff_pct: float   # |max thickness difference|, % chord
    camber_diff_pct: float      # |max camber difference|, % chord
    score: float                # combined score = rmse + weighted thickness/camber terms


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #
def _clean_surface(points: Iterable[Point]) -> tuple[np.ndarray, np.ndarray]:
    """Sort a surface by x, drop invalid rows and average duplicate x values."""
    rows = []
    for p in points:
        x, y = float(p[0]), float(p[1])
        if np.isfinite(x) and np.isfinite(y):
            rows.append((x, y))
    rows.sort(key=lambda r: r[0])
    if len(rows) < 2:
        raise ValueError("a surface needs at least two finite coordinate pairs")

    xs: list[float] = []
    ys: list[float] = []
    for x, y in rows:
        if xs and abs(x - xs[-1]) <= 1e-12:
            ys[-1] = 0.5 * (ys[-1] + y)
        else:
            xs.append(x)
            ys.append(y)
    if len(xs) < 2:
        raise ValueError("a surface needs at least two distinct x coordinates")
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _dust_to_zero(values: np.ndarray) -> None:
    values[np.abs(values) < 1e-12] = 0.0


def pack_normalized(x: np.ndarray, y_upper: np.ndarray, y_lower: np.ndarray) -> NormalizedAirfoil:
    """Build a :class:`NormalizedAirfoil` (metrics + Selig polyline) from surfaces.

    ``x`` must be ascending in chord units (0 = LE, 1 = TE) and shared by both
    surfaces.  No resampling or re-orientation is performed: use this for
    already-normalised / already-modified surfaces.
    """
    grid = np.array(x, dtype=float, copy=True)
    yu = np.array(y_upper, dtype=float, copy=True)
    yl = np.array(y_lower, dtype=float, copy=True)
    if grid.ndim != 1 or grid.size < 3:
        raise ValueError("x grid must be a 1-D array with at least 3 points")
    if yu.shape != grid.shape or yl.shape != grid.shape:
        raise ValueError("y_upper and y_lower must have the same shape as x")
    if not (np.all(np.isfinite(grid)) and np.all(np.isfinite(yu)) and np.all(np.isfinite(yl))):
        raise ValueError("coordinates must be finite")
    if np.any(np.diff(grid) <= 0.0):
        raise ValueError("x grid must be strictly ascending")

    _dust_to_zero(yu)
    _dust_to_zero(yl)

    thickness = yu - yl
    camber = 0.5 * (yu + yl)
    i_t = int(np.argmax(thickness))
    i_c = int(np.argmax(camber))

    selig = np.vstack(
        [
            np.column_stack((grid[::-1], yu[::-1])),  # upper TE -> LE
            np.column_stack((grid[1:], yl[1:])),      # lower LE -> TE
        ]
    )

    return NormalizedAirfoil(
        x=grid,
        y_upper=yu,
        y_lower=yl,
        selig=selig,
        max_thickness_pct=float(thickness[i_t] * 100.0),
        max_thickness_x_pct=float(grid[i_t] * 100.0),
        max_camber_pct=float(camber[i_c] * 100.0),
        max_camber_x_pct=float(grid[i_c] * 100.0),
        te_gap_pct=float(abs(yu[-1] - yl[-1]) * 100.0),
        min_thickness_pct=float(thickness.min() * 100.0),
    )


def normalize_airfoil(
    upper_points: Iterable[Point],
    lower_points: Iterable[Point],
    n_side: int = DEFAULT_POINTS_PER_SIDE,
    *,
    adjust_chord: bool = True,
) -> NormalizedAirfoil:
    """Normalise an upper/lower surface pair to Selig format and compute metrics.

    Parameters
    ----------
    upper_points, lower_points:
        Raw surface coordinates (any consistent unit / range).  Each surface is
        ordered by x automatically; duplicate x values are averaged.
    n_side:
        Number of cosine-spaced intervals per surface.  The resulting Selig
        polyline has ``2 * n_side + 1`` points (100 per side -> 201 points).
    adjust_chord:
        ``True`` (default, "coordinates adjustment"): translate the leading
        edge to (0, 0), scale to unit chord, **rotate the LE→TE chord line to
        y = 0** and cosine-resample.  ``False`` skips the rotation (the imported
        chord line orientation is preserved) while still scaling to unit chord
        and resampling on the cosine grid.
    """
    if n_side < 8:
        raise ValueError("n_side must be at least 8")

    xu, yu = _clean_surface(upper_points)
    xl, yl = _clean_surface(lower_points)

    # 1. Translate leading-edge region to x = 0 and scale to unit chord.
    x0 = min(xu[0], xl[0])
    x1 = max(xu[-1], xl[-1])
    chord = x1 - x0
    if chord <= 0.0:
        raise ValueError("degenerate airfoil with zero chord")

    xn_u = (xu - x0) / chord
    xn_l = (xl - x0) / chord

    # Reference y of the leading edge: average the y of whichever surface(s)
    # actually own the minimum-x point(s).  (If only the upper surface reaches
    # furthest forward, its nose point defines the origin.)  This keeps the
    # leading-edge point at (0, 0) instead of averaging with a clamped value.
    tol = 1e-9 * max(1.0, abs(x0))
    owners = []
    if abs(float(xu[0]) - x0) <= tol:
        owners.append(float(yu[0]))
    if abs(float(xl[0]) - x0) <= tol:
        owners.append(float(yl[0]))
    y_le = float(np.mean(owners)) if owners else 0.5 * (
        float(np.interp(x0, xu, yu)) + float(np.interp(x0, xl, yl))
    )
    yn_u = (yu - y_le) / chord
    yn_l = (yl - y_le) / chord

    # 2. Rotate about the leading edge so the trailing-edge midpoint lies on
    #    the x-axis.  This preserves thickness while giving a proper chord line.
    #    With adjust_chord=False the rotation is skipped (imported chord line
    #    orientation is kept as-is).
    if adjust_chord:
        y_te = 0.5 * (
            float(np.interp(1.0, xn_u, yn_u)) + float(np.interp(1.0, xn_l, yn_l))
        )
        angle = float(np.arctan2(y_te, 1.0))
        ca, sa = float(np.cos(angle)), float(np.sin(angle))

        xr_u = xn_u * ca + yn_u * sa
        yr_u = -xn_u * sa + yn_u * ca
        xr_l = xn_l * ca + yn_l * sa
        yr_l = -xn_l * sa + yn_l * ca
    else:
        xr_u, yr_u = xn_u, yn_u
        xr_l, yr_l = xn_l, yn_l

    # 3. Rescale after rotation so the longest extent is exactly unit chord.
    scale = max(float(xr_u.max()), float(xr_l.max()))
    xr_u, yr_u = xr_u / scale, yr_u / scale
    xr_l, yr_l = xr_l / scale, yr_l / scale

    # 4. Resample both surfaces on a common cosine-spaced grid (dense at LE/TE).
    theta = np.linspace(0.0, np.pi, n_side + 1)
    grid = 0.5 * (1.0 - np.cos(theta))
    y_upper = np.interp(grid, xr_u, yr_u)
    y_lower = np.interp(grid, xr_l, yr_l)

    # A couple of legacy rows have the "upper"/"lower" flags swapped (the
    # surface labelled flag 0 lies entirely below flag 1).  Detect that by a
    # negative mean thickness and swap so the result is a proper airfoil.
    if float(np.mean(y_upper - y_lower)) < 0.0:
        y_upper, y_lower = y_lower, y_upper

    grid[0] = 0.0
    grid[-1] = 1.0
    return pack_normalized(grid, y_upper, y_lower)


def split_selig(selig: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a Selig polyline (upper TE -> LE -> lower TE) into surfaces.

    Returns ``(grid, y_upper, y_lower)`` where ``grid`` is LE -> TE ascending
    and shared by both surfaces (interpolating the upper surface if needed).
    """
    arr = np.asarray(selig, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("Selig coordinates must be an (N, 2) array")
    n = arr.shape[0]
    if n < 5 or n % 2 == 0:
        raise ValueError(
            "Selig polyline must have an odd number of points (2 * n_side + 1)"
        )
    n_side = (n - 1) // 2
    grid = arr[n_side:, 0].copy()
    y_lower = arr[n_side:, 1].copy()
    upper = arr[: n_side + 1][::-1]  # LE -> TE
    if upper.shape == (grid.shape[0], 2) and np.allclose(upper[:, 0], grid, atol=1e-9):
        y_upper = upper[:, 1].copy()
    else:
        order = np.argsort(upper[:, 0])
        y_upper = np.interp(grid, upper[order, 0], upper[order, 1])
    if np.any(np.diff(grid) < 0.0):
        raise ValueError("Selig lower surface must run from the leading edge to the trailing edge")
    return grid, y_upper, y_lower


def normalized_from_selig(selig: np.ndarray) -> NormalizedAirfoil:
    """Rebuild a :class:`NormalizedAirfoil` from an already-normalised Selig polyline."""
    grid, y_upper, y_lower = split_selig(selig)
    return pack_normalized(grid, y_upper, y_lower)


# --------------------------------------------------------------------------- #
# Similarity matcher
# --------------------------------------------------------------------------- #
def make_signature(
    x: np.ndarray,
    y_upper: np.ndarray,
    y_lower: np.ndarray,
    *,
    max_thickness_pct: float | None = None,
    max_camber_pct: float | None = None,
) -> AirfoilSignature:
    """Create a signature from surfaces, optionally reusing pre-computed metrics."""
    grid = np.asarray(x, dtype=float)
    yu = np.asarray(y_upper, dtype=float)
    yl = np.asarray(y_lower, dtype=float)
    if max_thickness_pct is None:
        max_thickness_pct = float(np.max(yu - yl) * 100.0)
    if max_camber_pct is None:
        max_camber_pct = float(np.max(0.5 * (yu + yl)) * 100.0)
    return AirfoilSignature(
        grid=grid,
        upper=yu,
        lower=yl,
        max_thickness_pct=float(max_thickness_pct),
        max_camber_pct=float(max_camber_pct),
    )


def signature_from_normalized(geom: NormalizedAirfoil) -> AirfoilSignature:
    return AirfoilSignature(
        grid=geom.x,
        upper=geom.y_upper,
        lower=geom.y_lower,
        max_thickness_pct=geom.max_thickness_pct,
        max_camber_pct=geom.max_camber_pct,
    )


def signature_from_selig(
    selig: np.ndarray,
    *,
    max_thickness_pct: float,
    max_camber_pct: float,
) -> AirfoilSignature:
    """Fast signature from stored Selig coordinates + cached summary metrics."""
    grid, y_upper, y_lower = split_selig(selig)
    return AirfoilSignature(
        grid=grid,
        upper=y_upper,
        lower=y_lower,
        max_thickness_pct=float(max_thickness_pct),
        max_camber_pct=float(max_camber_pct),
    )


def airfoil_similarity(
    a: AirfoilSignature,
    b: AirfoilSignature,
    *,
    thickness_weight: float = 0.5,
    camber_weight: float = 0.5,
) -> SimilarityResult:
    """Geometric distance between two airfoils (lower score = more similar).

    ``rmse`` is the RMS difference of the upper and lower surfaces in chord
    units: ``sqrt(mean((du)^2) + mean((dl)^2)) / sqrt(2)``.  Thickness and
    camber differences (percentage points) are converted to chord fractions and
    added with configurable weights to form the final ``score``.
    """
    if a.grid.shape != b.grid.shape or not np.allclose(a.grid, b.grid, atol=1e-9):
        b_upper = np.interp(a.grid, b.grid, b.upper)
        b_lower = np.interp(a.grid, b.grid, b.lower)
    else:
        b_upper, b_lower = b.upper, b.lower

    du = a.upper - b_upper
    dl = a.lower - b_lower
    rmse = float(np.sqrt(0.5 * (np.mean(du * du) + np.mean(dl * dl))))
    thickness_diff = float(abs(a.max_thickness_pct - b.max_thickness_pct))
    camber_diff = float(abs(a.max_camber_pct - b.max_camber_pct))
    score = (
        rmse
        + float(thickness_weight) * thickness_diff / 100.0
        + float(camber_weight) * camber_diff / 100.0
    )
    return SimilarityResult(
        rmse=rmse,
        thickness_diff_pct=thickness_diff,
        camber_diff_pct=camber_diff,
        score=float(score),
    )


def similarity_percentage(result: SimilarityResult) -> float:
    """Map a similarity distance to a 0–100 % resemblance (100 % = identical).

    The combined score is an absolute surface-distance measure in chord units
    (plus weighted thickness/camber differences).  An exponential decay gives a
    readable percentage that is 100 % for identical shapes and falls smoothly
    for increasingly different airfoils (e.g. score 0.0057 → 94.5 %).
    """
    score = max(0.0, float(result.score))
    return float(100.0 * math.exp(-10.0 * score))


def rank_similar_airfoils(
    target: AirfoilSignature,
    candidates: Mapping[int, AirfoilSignature] | Iterable[tuple[int, AirfoilSignature]],
    *,
    top_n: int | None = None,
    exclude_ids: Iterable[int] = (),
) -> list[tuple[int, SimilarityResult]]:
    """Rank candidates by ascending similarity score to ``target``.

    Parameters
    ----------
    target:
        Signature of the reference airfoil.
    candidates:
        Mapping ``{airfoil_id: signature}`` or iterable of ``(id, signature)``.
    top_n:
        Optional limit on the number of results returned.
    exclude_ids:
        IDs to skip (normally the target itself).
    """
    excluded = set(exclude_ids)
    items = candidates.items() if isinstance(candidates, Mapping) else candidates
    ranked: list[tuple[int, SimilarityResult]] = []
    for key, signature in items:
        if key in excluded:
            continue
        ranked.append((key, airfoil_similarity(target, signature)))
    ranked.sort(key=lambda kv: (kv[1].score, kv[0]))
    if top_n is not None:
        ranked = ranked[: max(0, int(top_n))]
    return ranked


# --------------------------------------------------------------------------- #
# Geometry modification (Process > Modify airfoil)
# --------------------------------------------------------------------------- #
def scale_thickness(
    y_upper: np.ndarray, y_lower: np.ndarray, factor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Scale local thickness about the mean camber line (factor 1.0 = unchanged)."""
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError("thickness scale factor must be > 0")
    yu = np.asarray(y_upper, dtype=float)
    yl = np.asarray(y_lower, dtype=float)
    mean = 0.5 * (yu + yl)
    half = 0.5 * (yu - yl) * float(factor)
    return mean + half, mean - half


def scale_camber(
    y_upper: np.ndarray, y_lower: np.ndarray, factor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Scale the mean camber line while keeping local thickness unchanged."""
    if not np.isfinite(factor) or factor < 0.0:
        raise ValueError("camber scale factor must be >= 0")
    yu = np.asarray(y_upper, dtype=float)
    yl = np.asarray(y_lower, dtype=float)
    mean = 0.5 * (yu + yl) * float(factor)
    half = 0.5 * (yu - yl)
    return mean + half, mean - half


def set_trailing_edge_gap(
    grid: np.ndarray, y_upper: np.ndarray, y_lower: np.ndarray, gap_pct: float
) -> tuple[np.ndarray, np.ndarray]:
    """Set the trailing-edge gap (% chord) by opening/closing both surfaces linearly.

    The leading edge and the trailing-edge midpoint (camber) stay fixed; the
    upper surface moves up and the lower surface moves down by half the
    required change, ramped linearly from x = 0 to x = 1.
    """
    if not np.isfinite(gap_pct) or gap_pct < 0.0:
        raise ValueError("trailing-edge gap must be >= 0")
    g = np.asarray(grid, dtype=float)
    yu = np.asarray(y_upper, dtype=float)
    yl = np.asarray(y_lower, dtype=float)
    span = float(g[-1] - g[0])
    if span <= 0.0:
        raise ValueError("degenerate x grid")
    w = (g - g[0]) / span
    current_gap = float(yu[-1] - yl[-1])
    delta = float(gap_pct) / 100.0 - current_gap
    return yu + 0.5 * delta * w, yl - 0.5 * delta * w


def smooth_surfaces(
    y_upper: np.ndarray,
    y_lower: np.ndarray,
    strength: float = 0.5,
    passes: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth both surfaces with a 3-point weighted filter, pinning the endpoints.

    ``strength`` in [0, 1] blends between no smoothing (0) and a full
    ``[0.25, 0.5, 0.25]`` pass (1).  ``passes`` repeats the filter.  Endpoints
    (leading edge and trailing edge) are never changed, so the TE gap is kept.
    """
    if not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("smooth strength must be within [0, 1]")
    if passes < 0:
        raise ValueError("smooth passes must be >= 0")
    a = 0.25 * float(strength)

    def _smooth(arr: np.ndarray) -> np.ndarray:
        out = np.array(arr, dtype=float, copy=True)
        if out.size < 3 or a == 0.0:
            return out
        for _ in range(int(passes)):
            out[1:-1] = a * out[:-2] + (1.0 - 2.0 * a) * out[1:-1] + a * out[2:]
        return out

    return _smooth(y_upper), _smooth(y_lower)


def modify_airfoil(
    geom: NormalizedAirfoil,
    *,
    thickness_scale_pct: float = 100.0,
    camber_scale_pct: float = 100.0,
    thickness_pos_pct: float | None = None,
    camber_pos_pct: float | None = None,
    te_gap_pct: float | None = None,
    smooth_strength: float = 0.0,
    smooth_passes: int = 0,
) -> NormalizedAirfoil:
    """Apply the Process > Modify operations and return a new normalised airfoil.

    Order of operations: smoothing (if passes > 0), thickness scaling, camber
    scaling, trailing-edge gap adjustment (if ``te_gap_pct`` is not None),
    thickness peak position (``thickness_pos_pct`` % of chord from the leading
    edge) and camber peak position (``camber_pos_pct`` % of chord from the
    leading edge).  The TE wedge is applied before the peak moves so the final
    peak stations hit the requested percentages.
    ``thickness_scale_pct`` / ``camber_scale_pct`` are percentages relative to
    the input (100 = unchanged, 120 = 1.2x, 50 = half).

    Moving a peak position shifts only the corresponding distribution: the
    thickness distribution is shifted for ``thickness_pos_pct`` and the mean
    camber line for ``camber_pos_pct``, so both targets can be reached at the
    same time without one moving the other.
    """
    if not np.isfinite(thickness_scale_pct) or thickness_scale_pct <= 0.0:
        raise ValueError("thickness scale must be > 0 %")
    if not np.isfinite(camber_scale_pct) or camber_scale_pct < 0.0:
        raise ValueError("camber scale must be >= 0 %")
    if not np.isfinite(smooth_strength) or not 0.0 <= smooth_strength <= 1.0:
        raise ValueError("smooth strength must be within [0, 1]")
    if int(smooth_passes) < 0:
        raise ValueError("smooth passes must be >= 0")
    for name, val in (("thickness position", thickness_pos_pct), ("camber position", camber_pos_pct)):
        if val is not None and (not np.isfinite(float(val)) or not (1.0 <= float(val) <= 99.0)):
            raise ValueError(f"{name} must be within 1..99 % of chord")

    grid = np.array(geom.x, dtype=float, copy=True)
    yu = np.array(geom.y_upper, dtype=float, copy=True)
    yl = np.array(geom.y_lower, dtype=float, copy=True)

    if smooth_passes > 0 and smooth_strength > 0.0:
        yu, yl = smooth_surfaces(yu, yl, smooth_strength, smooth_passes)
    if float(thickness_scale_pct) != 100.0:
        yu, yl = scale_thickness(yu, yl, float(thickness_scale_pct) / 100.0)
    if float(camber_scale_pct) != 100.0:
        yu, yl = scale_camber(yu, yl, float(camber_scale_pct) / 100.0)
    if te_gap_pct is not None:
        yu, yl = set_trailing_edge_gap(grid, yu, yl, float(te_gap_pct))
    out = pack_normalized(grid, yu, yl)
    if thickness_pos_pct is not None:
        out = set_max_thickness_location(out, float(thickness_pos_pct))
    if camber_pos_pct is not None:
        out = set_max_camber_location(out, float(camber_pos_pct))

    return out


# --------------------------------------------------------------------------- #
# Coordinate adjustment / repanelling (Process menu)
# --------------------------------------------------------------------------- #
def _cosine_grid(n_side: int) -> np.ndarray:
    if n_side < 8:
        raise ValueError("n_side must be at least 8")
    theta = np.linspace(0.0, np.pi, n_side + 1)
    grid = 0.5 * (1.0 - np.cos(theta))
    grid[0] = 0.0
    grid[-1] = 1.0
    return grid


def adjust_coordinates(
    coords: NormalizedAirfoil | np.ndarray,
    n_side: int = DEFAULT_POINTS_PER_SIDE,
) -> NormalizedAirfoil:
    """Re-align an airfoil's LE→TE chord line to y=0 and normalise to unit chord.

    Accepts a :class:`NormalizedAirfoil` or a Selig coordinate polyline (e.g.
    straight from the database).  The result is always LE at (0, 0), chord
    line on y=0, unit chord and cosine-resampled to ``2*n_side+1`` Selig points.
    """
    if isinstance(coords, NormalizedAirfoil):
        upper = list(zip(coords.x, coords.y_upper))
        lower = list(zip(coords.x, coords.y_lower))
        return normalize_airfoil(upper, lower, n_side=n_side, adjust_chord=True)

    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 5:
        raise ValueError("coords must be a NormalizedAirfoil or an (N, 2) Selig polyline")
    # In Selig order the polyline starts and ends at the trailing edge, so the
    # leading edge is the point farthest from the trailing-edge midpoint.
    # (Using min-x would pick the wrong split on a tilted airfoil.)
    te_mid = 0.5 * (arr[0] + arr[-1])
    dist2 = ((arr - te_mid) ** 2).sum(axis=1)
    i_le = int(np.argmax(dist2))
    if i_le == 0 or i_le == arr.shape[0] - 1:
        raise ValueError("could not locate the leading edge (farthest point from TE) in the polyline")

    # Rigidly de-rotate the whole polyline about the true LE point so the
    # LE→TE-midpoint chord line is horizontal BEFORE normalisation (using the
    # min-x point as origin would shear a tilted nose).
    le = arr[i_le]
    chord_vec = te_mid - le
    norm = float(np.hypot(chord_vec[0], chord_vec[1]))
    if norm <= 0.0:
        raise ValueError("degenerate airfoil with zero chord")
    ca = float(chord_vec[0] / norm)
    sa = float(chord_vec[1] / norm)
    rel = arr - le
    derot = np.column_stack((rel[:, 0] * ca + rel[:, 1] * sa, -rel[:, 0] * sa + rel[:, 1] * ca))

    upper_pts = [tuple(p) for p in derot[: i_le + 1]]
    lower_pts = [tuple(p) for p in derot[i_le:]]
    return normalize_airfoil(upper_pts, lower_pts, n_side=n_side, adjust_chord=True)


def repanel_airfoil(
    geom: NormalizedAirfoil, n_side: int = DEFAULT_POINTS_PER_SIDE
) -> NormalizedAirfoil:
    """Cosine-redistribute the panel nodes (PCHIP interpolation, TE/LE pinned)."""
    grid = _cosine_grid(int(n_side))
    upper = PchipInterpolator(geom.x, geom.y_upper)(grid)
    lower = PchipInterpolator(geom.x, geom.y_lower)(grid)
    return pack_normalized(grid, upper, lower)


# --------------------------------------------------------------------------- #
# NACA parametric generators
# --------------------------------------------------------------------------- #
def _naca_thickness(x: np.ndarray, t_fraction: float, closed_te: bool = True) -> np.ndarray:
    c4 = -0.1036 if closed_te else -0.1015
    return 5.0 * t_fraction * (
        0.2969 * np.sqrt(np.clip(x, 0.0, 1.0))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        + c4 * x**4
    )


def generate_naca4(
    max_camber_pct: float = 2.0,
    camber_position_tenths: float = 4.0,
    max_thickness_pct: float = 12.0,
    n_side: int = DEFAULT_POINTS_PER_SIDE,
    *,
    closed_te: bool = True,
) -> NormalizedAirfoil:
    """Generate a NACA 4-digit airfoil (e.g. 2.0, 4, 12.0 -> NACA 2412).

    ``max_camber_pct`` is m in % chord, ``camber_position_tenths`` is p in
    tenths of chord (4 -> 0.40) and ``max_thickness_pct`` is t in % chord.
    """
    m = float(max_camber_pct) / 100.0
    p = float(camber_position_tenths) / 10.0
    t = float(max_thickness_pct) / 100.0
    if not np.isfinite(m) or not (-0.001 <= m <= 9.5):
        raise ValueError("max camber must be between 0 and 9.5 % chord")
    if m > 0.0 and not (0.05 <= p <= 0.95):
        raise ValueError("camber position must be between 0.5 and 9.5 tenths of chord")
    if not np.isfinite(t) or not (0.5 <= float(max_thickness_pct) <= 60.0):
        raise ValueError("max thickness must be between 0.5 and 60 % chord")

    x = _cosine_grid(int(n_side))
    yt = _naca_thickness(x, t, closed_te=closed_te)
    if m <= 0.0 or p <= 0.0:
        yc = np.zeros_like(x)
    else:
        yc = np.where(
            x < p,
            m / p**2 * (2.0 * p * x - x**2),
            m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
        )
    upper = list(zip(x * 100.0, (yc + yt) * 100.0))
    lower = list(zip(x * 100.0, (yc - yt) * 100.0))
    return normalize_airfoil(upper, lower, n_side=n_side, adjust_chord=True)


# Standard NACA 5-digit mean-line K1 table (relative shape by camber position
# m).  The magnitude is calibrated so 23012 reproduces the standard ~1.8 % max
# camber at 15 % chord (matching the legacy coordinate library).
_NACA5_M = np.array([0.05, 0.10, 0.15, 0.20, 0.25])
_NACA5_K1_REL = np.array([361.4, 51.64, 15.957, 6.643, 3.230])
_NACA5_K1_CAL = 38.0 / 15.957


def generate_naca5(code: str, n_side: int = DEFAULT_POINTS_PER_SIDE) -> NormalizedAirfoil:
    """Generate a NACA 5-digit airfoil from its 5-character code (e.g. ``"23012"``).

    Digit 1 sets the design lift coefficient (Cl = 0.15·d1), digits 2–3 set the
    chordwise camber position (m = d2d3 / 200) and digits 4–5 set the thickness
    in % chord.
    """
    code = str(code).strip()
    if not re.fullmatch(r"\d{5}", code):
        raise ValueError("NACA 5-digit code must be exactly 5 digits (e.g. 23012)")
    d1 = int(code[0])
    m = int(code[1:3]) / 200.0
    thickness_pct = float(int(code[3:5]))
    if d1 < 1:
        raise ValueError("first NACA 5-digit digit must be 1 or higher")
    if not (0.02 <= m <= 0.35):
        raise ValueError("camber position digits out of supported range (m 0.02–0.35)")
    if not (0.5 <= thickness_pct <= 35.0):
        raise ValueError("thickness code out of range (5–35 %)")

    cl = 0.15 * d1
    k1 = float(np.exp(np.interp(m, _NACA5_M, np.log(_NACA5_K1_REL)))) * _NACA5_K1_CAL * (cl / 0.3)
    x = _cosine_grid(int(n_side))
    yt = _naca_thickness(x, thickness_pct / 100.0, closed_te=True)
    yc = np.where(
        x < m,
        (k1 / 6.0) * (x**3 - 3.0 * m * x**2 + m * m * (3.0 - m) * x),
        (k1 * m**3 / 6.0) * (1.0 - x),
    )
    upper = list(zip(x * 100.0, (yc + yt) * 100.0))
    lower = list(zip(x * 100.0, (yc - yt) * 100.0))
    return normalize_airfoil(upper, lower, n_side=n_side, adjust_chord=True)


# --------------------------------------------------------------------------- #
# Graphical reconstruction (draggable control points)
# --------------------------------------------------------------------------- #
def _validate_control_x(x_ctrl: np.ndarray) -> np.ndarray:
    xc = np.asarray(x_ctrl, dtype=float)
    if xc.ndim != 1 or xc.size < 4:
        raise ValueError("at least 4 control points are required")
    if not np.all(np.isfinite(xc)) or np.any(np.diff(xc) <= 0.0):
        raise ValueError("control point x stations must be strictly increasing")
    if abs(float(xc[0])) > 1e-9 or abs(float(xc[-1]) - 1.0) > 1e-9:
        raise ValueError("control point stations must start at 0 and end at 1")
    return xc


def airfoil_from_control_points(
    x_ctrl: Sequence[float],
    upper_y_ctrl: Sequence[float],
    lower_y_ctrl: Sequence[float],
    n_side: int = DEFAULT_POINTS_PER_SIDE,
) -> NormalizedAirfoil:
    """Rebuild an airfoil from upper/lower spline control points (PCHIP)."""
    xc = _validate_control_x(np.asarray(x_ctrl, dtype=float))
    yu_c = np.asarray(upper_y_ctrl, dtype=float)
    yl_c = np.asarray(lower_y_ctrl, dtype=float)
    if yu_c.shape != xc.shape or yl_c.shape != xc.shape:
        raise ValueError("upper/lower control point arrays must match x_ctrl length")
    if not (np.all(np.isfinite(yu_c)) and np.all(np.isfinite(yl_c))):
        raise ValueError("control point y values must be finite")
    grid = _cosine_grid(int(n_side))
    yu = PchipInterpolator(xc, yu_c)(grid)
    yl = PchipInterpolator(xc, yl_c)(grid)
    return pack_normalized(grid, yu, yl)


def airfoil_from_thickness_camber(
    x_ctrl: Sequence[float],
    thickness_ctrl: Sequence[float],
    camber_ctrl: Sequence[float],
    n_side: int = DEFAULT_POINTS_PER_SIDE,
) -> NormalizedAirfoil:
    """Rebuild an airfoil from external thickness-distribution and camber-line splines."""
    xc = _validate_control_x(np.asarray(x_ctrl, dtype=float))
    tc = np.asarray(thickness_ctrl, dtype=float)
    cc = np.asarray(camber_ctrl, dtype=float)
    if tc.shape != xc.shape or cc.shape != xc.shape:
        raise ValueError("thickness/camber control arrays must match x_ctrl length")
    if not (np.all(np.isfinite(tc)) and np.all(np.isfinite(cc))):
        raise ValueError("control values must be finite")
    if np.any(tc < -1e-9):
        raise ValueError("thickness distribution must be non-negative")
    grid = _cosine_grid(int(n_side))
    t = np.clip(PchipInterpolator(xc, tc)(grid), 0.0, None)
    c = PchipInterpolator(xc, cc)(grid)
    return pack_normalized(grid, c + 0.5 * t, c - 0.5 * t)


# --------------------------------------------------------------------------- #
# Blending / mixing airfoils (Process menu)
# --------------------------------------------------------------------------- #
def _surface_on_grid(geom: NormalizedAirfoil, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if geom.x.shape == grid.shape and np.allclose(geom.x, grid):
        return geom.y_upper.copy(), geom.y_lower.copy()
    return np.interp(grid, geom.x, geom.y_upper), np.interp(grid, geom.x, geom.y_lower)


def _finer_grid(a: NormalizedAirfoil, b: NormalizedAirfoil) -> np.ndarray:
    if a.x.shape[0] >= b.x.shape[0]:
        return a.x.copy()
    return b.x.copy()


def _check_percent(value: float, name: str) -> float:
    if not np.isfinite(value) or not (0.0 <= float(value) <= 100.0):
        raise ValueError(f"{name} must be between 0 and 100 %")
    return float(value) / 100.0


def blend_airfoils(a: NormalizedAirfoil, b: NormalizedAirfoil, mix: float) -> NormalizedAirfoil:
    """Linear blend of two airfoils: ``mix`` = 0 -> A, 1 -> B (0..1)."""
    if not np.isfinite(mix) or not (0.0 <= float(mix) <= 1.0):
        raise ValueError("mix must be within [0, 1]")
    t = float(mix)
    grid = _finer_grid(a, b)
    au, al = _surface_on_grid(a, grid)
    bu, bl = _surface_on_grid(b, grid)
    return pack_normalized(grid, (1.0 - t) * au + t * bu, (1.0 - t) * al + t * bl)


def combine_upper_lower(
    geom_upper: NormalizedAirfoil, geom_lower: NormalizedAirfoil
) -> NormalizedAirfoil:
    """Take the upper surface of ``geom_upper`` and the lower surface of ``geom_lower``."""
    grid = _finer_grid(geom_upper, geom_lower)
    yu, _ = _surface_on_grid(geom_upper, grid)
    _, yl = _surface_on_grid(geom_lower, grid)
    return pack_normalized(grid, yu, yl)


def combine_thickness_camber(
    geom_thickness: NormalizedAirfoil, geom_camber: NormalizedAirfoil
) -> NormalizedAirfoil:
    """Thickness envelope of ``geom_thickness`` + mean camber line of ``geom_camber``."""
    grid = _finer_grid(geom_thickness, geom_camber)
    tu, tl = _surface_on_grid(geom_thickness, grid)
    t = np.clip(tu - tl, 0.0, None)
    cu, cl = _surface_on_grid(geom_camber, grid)
    c = 0.5 * (cu + cl)
    return pack_normalized(grid, c + 0.5 * t, c - 0.5 * t)


def blend_front_rear(
    a: NormalizedAirfoil,
    b: NormalizedAirfoil,
    front_pct: float,
    rear_pct: float,
) -> NormalizedAirfoil:
    """Blend A->B with one ratio at the LE (front) and another at the TE (rear).

    The weight ramps smoothly from ``front_pct`` at x=0 to ``rear_pct`` at x=1
    using a cubic smoothstep.  0 % = A, 100 % = B.
    """
    f = _check_percent(front_pct, "front mix")
    r = _check_percent(rear_pct, "rear mix")
    grid = _finer_grid(a, b)
    au, al = _surface_on_grid(a, grid)
    bu, bl = _surface_on_grid(b, grid)
    s = 3.0 * grid**2 - 2.0 * grid**3
    w = f + (r - f) * s
    return pack_normalized(grid, (1.0 - w) * au + w * bu, (1.0 - w) * al + w * bl)


def blend_upper_lower(
    a: NormalizedAirfoil,
    b: NormalizedAirfoil,
    upper_pct: float,
    lower_pct: float,
) -> NormalizedAirfoil:
    """Independent A→B blend percentages (0–100) for the upper and lower surface."""
    up = _check_percent(upper_pct, "upper-surface mix")
    lp = _check_percent(lower_pct, "lower-surface mix")
    grid = _finer_grid(a, b)
    au, al = _surface_on_grid(a, grid)
    bu, bl = _surface_on_grid(b, grid)
    return pack_normalized(
        grid,
        (1.0 - up) * au + up * bu,
        (1.0 - lp) * al + lp * bl,
    )


def blend_shape_camber(
    a: NormalizedAirfoil,
    b: NormalizedAirfoil,
    thickness_pct: float,
    camber_pct: float,
) -> NormalizedAirfoil:
    """Independent A→B blend percentages (0–100) for thickness distribution and camber line."""
    tp = _check_percent(thickness_pct, "thickness-distribution mix")
    cp = _check_percent(camber_pct, "camber-line mix")
    grid = _finer_grid(a, b)
    au, al = _surface_on_grid(a, grid)
    bu, bl = _surface_on_grid(b, grid)
    ta = au - al
    tb = bu - bl
    ca = 0.5 * (au + al)
    cb = 0.5 * (bu + bl)
    t = np.clip((1.0 - tp) * ta + tp * tb, 0.0, None)
    c = (1.0 - cp) * ca + cp * cb
    return pack_normalized(grid, c + 0.5 * t, c - 0.5 * t)


# --------------------------------------------------------------------------- #
# Roughness analysis + Savitzky-Golay / spline smoothing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RoughnessReport:
    """Second-derivative roughness / curvature spikes for upper and lower surfaces."""

    x: np.ndarray
    upper_curvature: np.ndarray    # |κ| along upper surface (same length as x)
    lower_curvature: np.ndarray    # |κ| along lower surface
    roughness_x: np.ndarray        # x stations of the |Δ²y| roughness curves
    upper_roughness_curve: np.ndarray  # |second difference| of y_upper
    lower_roughness_curve: np.ndarray  # |second difference| of y_lower
    upper_spikes: np.ndarray       # integer indices into ``roughness_x``
    lower_spikes: np.ndarray
    upper_roughness: float         # RMS of second differences of y_upper
    lower_roughness: float
    total_roughness: float


def curvature_along_spline(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Absolute curvature |κ| along a 2-D polyline (finite differences)."""
    gx = np.asarray(x, dtype=float)
    gy = np.asarray(y, dtype=float)
    if gx.shape != gy.shape or gx.size < 3:
        raise ValueError("x and y must be 1-D arrays of equal length >= 3")
    dx = np.gradient(gx)
    dy = np.gradient(gy)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    denom = (dx * dx + dy * dy) ** 1.5
    denom = np.where(denom < 1e-15, 1e-15, denom)
    return np.abs(dx * ddy - dy * ddx) / denom


def _find_roughness_spikes(
    curve: np.ndarray, *, threshold: float = 4.0, edge_guard: int = 2
) -> np.ndarray:
    """Locate local maxima of a roughness curve that stand out from its median/MAD."""
    c = np.asarray(curve, dtype=float)
    n = c.size
    if n < 2 * edge_guard + 3:
        return np.asarray([], dtype=int)
    interior = c[edge_guard : n - edge_guard]
    med = float(np.median(interior))
    mad = float(np.median(np.abs(interior - med)))
    cutoff = med + float(threshold) * max(mad, 1e-12)
    lo = max(1, edge_guard)
    hi = n - max(1, edge_guard)
    spikes = [
        i
        for i in range(lo, hi)
        if c[i] > c[i - 1] and c[i] >= c[i + 1] and c[i] > cutoff
    ]
    return np.asarray(spikes, dtype=int)


def roughness_report(geom: NormalizedAirfoil, *, spike_threshold: float = 4.0) -> RoughnessReport:
    """Compute curvature, second-derivative roughness curves, spike indices and scores.

    Roughness curves are ``|Δ²y|`` along each surface (plotted against
    ``roughness_x``); spikes are local maxima above median + threshold·MAD.
    The scalar roughness score is the RMS of the second differences.
    """
    cu = curvature_along_spline(geom.x, geom.y_upper)
    cl = curvature_along_spline(geom.x, geom.y_lower)
    ru_curve = np.abs(np.diff(geom.y_upper, n=2))
    rl_curve = np.abs(np.diff(geom.y_lower, n=2))
    ru = float(np.sqrt(np.mean(ru_curve**2)))
    rl = float(np.sqrt(np.mean(rl_curve**2)))
    total = float(np.sqrt(0.5 * (ru * ru + rl * rl)))
    return RoughnessReport(
        x=geom.x.copy(),
        upper_curvature=cu,
        lower_curvature=cl,
        roughness_x=geom.x[1:-1].copy(),
        upper_roughness_curve=ru_curve,
        lower_roughness_curve=rl_curve,
        upper_spikes=_find_roughness_spikes(ru_curve, threshold=spike_threshold),
        lower_spikes=_find_roughness_spikes(rl_curve, threshold=spike_threshold),
        upper_roughness=ru,
        lower_roughness=rl,
        total_roughness=total,
    )


def smooth_panel_distribution(
    geom: NormalizedAirfoil, strength: float = 0.5, passes: int = 1
) -> NormalizedAirfoil:
    """XFoil-style panel-distribution smoothing (pinned LE/TE, 3-point filter)."""
    yu, yl = smooth_surfaces(geom.y_upper, geom.y_lower, strength=strength, passes=passes)
    return pack_normalized(geom.x.copy(), yu, yl)


def savgol_smooth_airfoil(
    geom: NormalizedAirfoil,
    *,
    window: int = 11,
    polyorder: int = 3,
    passes: int = 1,
) -> NormalizedAirfoil:
    """Savitzky-Golay smoothing of both surfaces; LE and TE endpoints stay pinned."""
    window = int(window)
    polyorder = int(polyorder)
    passes = int(passes)
    if window % 2 == 0 or window < 5:
        raise ValueError("Savitzky-Golay window must be an odd integer >= 5")
    if window > geom.x.size:
        raise ValueError("Savitzky-Golay window cannot exceed the number of points")
    if polyorder < 1 or polyorder >= window:
        raise ValueError("polyorder must be >= 1 and smaller than the window")
    if passes < 1:
        raise ValueError("passes must be >= 1")

    yu = np.array(geom.y_upper, dtype=float, copy=True)
    yl = np.array(geom.y_lower, dtype=float, copy=True)
    u0, u1 = float(yu[0]), float(yu[-1])
    l0, l1 = float(yl[0]), float(yl[-1])
    for _ in range(passes):
        yu = savgol_filter(yu, window, polyorder, mode="interp")
        yl = savgol_filter(yl, window, polyorder, mode="interp")
        yu[0], yu[-1] = u0, u1
        yl[0], yl[-1] = l0, l1
    return pack_normalized(geom.x.copy(), yu, yl)


def spline_smooth_airfoil(
    geom: NormalizedAirfoil, *, smoothing: float = 0.00005
) -> NormalizedAirfoil:
    """Univariate-spline smoothing of both surfaces (parameterised by point index).

    Using the panel index as the spline parameter gives uniform smoothing along
    the cosine-clustered nodes (raw x-parametrisation over-weights the nose/TE).
    ``smoothing`` is the spline residual sum-of-squares tolerance (0 = interpolate).
    Endpoints stay pinned.  Uses the pure-NumPy cubic smoothing spline in
    :mod:`utils.math_utils` (no SciPy dependency).
    """
    if not np.isfinite(smoothing) or float(smoothing) < 0.0:
        raise ValueError("spline smoothing must be >= 0")

    def _smooth(y: np.ndarray) -> np.ndarray:
        out = smoothing_spline(np.asarray(y, dtype=float), float(smoothing))
        out[0], out[-1] = float(y[0]), float(y[-1])
        return out

    yu = _smooth(np.asarray(geom.y_upper, dtype=float))
    yl = _smooth(np.asarray(geom.y_lower, dtype=float))
    return pack_normalized(geom.x.copy(), yu, yl)


def smooth_airfoil(
    geom: NormalizedAirfoil,
    *,
    method: str = "savgol",
    window: int = 11,
    polyorder: int = 3,
    passes: int = 1,
    smoothing: float = 0.00005,
) -> NormalizedAirfoil:
    """Apply Savitzky-Golay (``method='savgol'``) or spline (``method='spline'``) smoothing."""
    method = str(method).lower()
    if method in ("savgol", "savitzky-golay", "savitzky_golay"):
        return savgol_smooth_airfoil(geom, window=window, polyorder=polyorder, passes=passes)
    if method == "spline":
        return spline_smooth_airfoil(geom, smoothing=smoothing)
    raise ValueError(f"unknown smoothing method: {method!r}")


# --------------------------------------------------------------------------- #
# Type 4 "Polar data setting" geometry modifications
# --------------------------------------------------------------------------- #
def set_max_thickness(geom: NormalizedAirfoil, target_pct: float) -> NormalizedAirfoil:
    """Scale local thickness so the maximum thickness equals ``target_pct`` % chord."""
    target = float(target_pct)
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("max thickness target must be > 0 %")
    if geom.max_thickness_pct <= 1e-9:
        raise ValueError("source airfoil has zero thickness")
    return modify_airfoil(geom, thickness_scale_pct=100.0 * target / geom.max_thickness_pct)


def set_max_camber(geom: NormalizedAirfoil, target_pct: float) -> NormalizedAirfoil:
    """Set the maximum camber to ``target_pct`` % chord (scales existing camber or adds parabolic camber)."""
    target = float(target_pct)
    if not np.isfinite(target) or target < 0.0:
        raise ValueError("max camber target must be >= 0 %")
    current = geom.max_camber_pct
    if current > 0.05:
        return modify_airfoil(geom, camber_scale_pct=100.0 * target / current)
    if target <= 0.01:
        return modify_airfoil(geom, camber_scale_pct=0.0)
    # Symmetric source: add a standard parabolic mean line with max camber at 40 % chord.
    x = geom.x
    m = target / 100.0
    p = 0.4
    yc = np.where(
        x < p,
        m / p**2 * (2.0 * p * x - x**2),
        m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
    )
    t = geom.y_upper - geom.y_lower
    return pack_normalized(x.copy(), yc + 0.5 * t, yc - 0.5 * t)


def _shift_peak_distribution(
    x: np.ndarray, values: np.ndarray, current_pct: float, target_pct: float
) -> np.ndarray:
    """Warp a distribution along x so its peak moves from ``current_pct`` to ``target_pct``.

    The endpoints (leading edge x=0 and trailing edge x=1) stay fixed and the
    station mapping is monotone, so a peak at ``current_pct`` lands on
    ``target_pct`` while the values at the LE/TE are preserved.
    """
    c = float(np.clip(current_pct, 1.0, 99.0)) / 100.0
    t = float(np.clip(target_pct, 1.0, 99.0)) / 100.0
    if abs(t - c) < 1e-12:
        return np.array(values, dtype=float, copy=True)
    # Inverse of the piecewise-linear map old_station -> new_station that sends c -> t.
    x_old = np.where(
        x <= t,
        x * (c / t),
        c + (x - t) * ((1.0 - c) / (1.0 - t)),
    )
    return np.interp(x_old, x, values)


def set_max_thickness_location(geom: NormalizedAirfoil, target_pct: float) -> NormalizedAirfoil:
    """Move the station of maximum thickness to ``target_pct`` % chord from the leading edge.

    Only the thickness distribution is warped; the mean camber line is unchanged,
    so the max-camber value and position are preserved.
    """
    target = float(target_pct)
    if not np.isfinite(target) or not (1.0 <= target <= 99.0):
        raise ValueError("peak position must be within 1..99 % chord")
    current = float(geom.max_thickness_x_pct)
    if abs(target - current) < 1e-9:
        return geom
    thickness = geom.y_upper - geom.y_lower
    camber = 0.5 * (geom.y_upper + geom.y_lower)
    new_t = _shift_peak_distribution(geom.x, thickness, current, target)
    return pack_normalized(
        geom.x.copy(), camber + 0.5 * new_t, camber - 0.5 * new_t
    )


def set_max_camber_location(geom: NormalizedAirfoil, target_pct: float) -> NormalizedAirfoil:
    """Move the station of maximum camber to ``target_pct`` % chord from the leading edge.

    Only the mean camber line is warped; the thickness distribution is unchanged,
    so the max-thickness value and position are preserved.  Symmetric sections
    (no positive camber) are returned unchanged.
    """
    target = float(target_pct)
    if not np.isfinite(target) or not (1.0 <= target <= 99.0):
        raise ValueError("peak position must be within 1..99 % chord")
    if geom.max_camber_pct <= 0.05:
        return geom
    current = float(geom.max_camber_x_pct)
    if abs(target - current) < 1e-9:
        return geom
    camber = 0.5 * (geom.y_upper + geom.y_lower)
    thickness = geom.y_upper - geom.y_lower
    new_c = _shift_peak_distribution(geom.x, camber, current, target)
    return pack_normalized(
        geom.x.copy(), new_c + 0.5 * thickness, new_c - 0.5 * thickness
    )


def scale_leading_edge_radius(
    geom: NormalizedAirfoil, radius_pct: float, blend_pct: float = 10.0
) -> NormalizedAirfoil:
    """Scale the leading-edge radius (roughly proportional to thickness²) blended over ``blend_pct`` % chord."""
    factor = float(radius_pct)
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError("leading edge radius factor must be > 0 %")
    b = float(blend_pct) / 100.0
    if not np.isfinite(b) or b <= 0.0:
        raise ValueError("leading edge blend must be > 0 % chord")
    if abs(factor - 100.0) < 1e-9:
        return geom
    s = math.sqrt(factor / 100.0)
    w = np.clip(1.0 - geom.x / b, 0.0, 1.0)
    t = geom.y_upper - geom.y_lower
    c = 0.5 * (geom.y_upper + geom.y_lower)
    t2 = t * (1.0 + (s - 1.0) * w)
    return pack_normalized(geom.x.copy(), c + 0.5 * t2, c - 0.5 * t2)


def set_trailing_edge_thickness(
    geom: NormalizedAirfoil, thickness_pct: float, blend_pct: float = 40.0
) -> NormalizedAirfoil:
    """Set the trailing-edge gap (% chord), blending only over the last ``blend_pct`` % of chord."""
    target = float(thickness_pct)
    if not np.isfinite(target) or target < 0.0:
        raise ValueError("trailing edge thickness must be >= 0 %")
    b = float(blend_pct) / 100.0
    if not np.isfinite(b) or b <= 0.0:
        raise ValueError("trailing edge blend must be > 0 % chord")
    current = float(geom.y_upper[-1] - geom.y_lower[-1])
    delta = target / 100.0 - current
    w = np.clip((geom.x - (1.0 - b)) / b, 0.0, 1.0)
    return pack_normalized(
        geom.x.copy(), geom.y_upper + 0.5 * delta * w, geom.y_lower - 0.5 * delta * w
    )


def deflect_flap(
    geom: NormalizedAirfoil, deflection_deg: float, hinge_pct_from_te: float = 20.0
) -> NormalizedAirfoil:
    """Deflect the trailing part as a rigid flap; positive angle = down, hinge measured from T.E."""
    angle_deg = float(deflection_deg)
    if not np.isfinite(angle_deg):
        raise ValueError("flap deflection must be finite")
    hinge_pct = float(hinge_pct_from_te)
    if not np.isfinite(hinge_pct) or not (0.0 < hinge_pct < 100.0):
        raise ValueError("flap hinge must be within 0..100 % from the trailing edge")
    if abs(angle_deg) < 1e-12:
        return geom
    h = 1.0 - hinge_pct / 100.0
    x = geom.x
    yu = geom.y_upper
    yl = geom.y_lower
    yh = 0.5 * (float(np.interp(h, x, yu)) + float(np.interp(h, x, yl)))
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)

    def _transform(side_y: np.ndarray) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        for xi, yi in zip(x, side_y):
            if xi < h - 1e-12:
                pts.append((float(xi), float(yi)))
        # Insert the surface point at the hinge line (rotated with the flap).
        y_at_h = float(np.interp(h, x, side_y))
        dx0, dy0 = 0.0, y_at_h - yh
        pts.append((h + dx0 * ca + dy0 * sa, yh - dx0 * sa + dy0 * ca))
        for xi, yi in zip(x, side_y):
            if xi > h + 1e-12:
                dx, dy = float(xi) - h, float(yi) - yh
                pts.append((h + dx * ca + dy * sa, yh - dx * sa + dy * ca))
        return pts

    upper_pts = _transform(yu)
    lower_pts = _transform(yl)
    return normalize_airfoil(
        upper_pts, lower_pts, n_side=geom.x.size - 1, adjust_chord=False
    )


def apply_type4_modifications(
    geom: NormalizedAirfoil,
    *,
    thickness_pct: float | None = None,
    thickness_pos_pct: float | None = None,
    camber_pct: float | None = None,
    camber_pos_pct: float | None = None,
    le_radius_pct: float | None = None,
    le_blend_pct: float = 10.0,
    te_thickness_pct: float | None = None,
    te_blend_pct: float = 40.0,
    flap_deg: float | None = None,
    flap_hinge_pct: float = 20.0,
) -> NormalizedAirfoil:
    """Apply all enabled Type 4 "Polar data setting" geometry changes in order."""
    out = geom
    if thickness_pct is not None:
        out = set_max_thickness(out, thickness_pct)
    if thickness_pos_pct is not None:
        out = set_max_thickness_location(out, thickness_pos_pct)
    if camber_pct is not None:
        out = set_max_camber(out, camber_pct)
    if camber_pos_pct is not None:
        out = set_max_camber_location(out, camber_pos_pct)
    if le_radius_pct is not None:
        out = scale_leading_edge_radius(out, le_radius_pct, le_blend_pct)
    if te_thickness_pct is not None:
        out = set_trailing_edge_thickness(out, te_thickness_pct, te_blend_pct)
    if flap_deg is not None and abs(float(flap_deg)) > 1e-12:
        out = deflect_flap(out, flap_deg, flap_hinge_pct)
    return out
