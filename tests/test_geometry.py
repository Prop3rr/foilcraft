"""Unit tests for the GUI-independent geometry module (run with pytest)."""

from __future__ import annotations

import numpy as np
import pytest

from src.geometry import normalize_airfoil


def naca4(m: float, p: float, t: float, n: int = 120) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Closed-TE NACA 4-digit airfoil in percent chord, LE -> TE per surface."""
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    # Closed-trailing-edge thickness distribution (-0.1036 instead of -0.1015).
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
    xu = x * 100.0
    yu = (yc + yt) * 100.0
    xl = x * 100.0
    yl = (yc - yt) * 100.0
    return list(zip(xu, yu)), list(zip(xl, yl))


def test_naca2412_metrics_and_selig_order():
    upper, lower = naca4(m=0.02, p=0.4, t=0.12)
    g = normalize_airfoil(upper, lower)

    # Metrics match the analytic NACA 2412 values closely.
    assert g.max_thickness_pct == pytest.approx(12.0, abs=0.1)
    assert g.max_thickness_x_pct == pytest.approx(30.0, abs=1.0)
    assert g.max_camber_pct == pytest.approx(2.0, abs=0.1)
    assert g.max_camber_x_pct == pytest.approx(40.0, abs=1.5)

    # Selig layout: upper TE -> LE -> lower TE, 2*n_side+1 points.
    selig = g.selig
    assert selig.shape == (201, 2)
    assert selig[0, 0] == pytest.approx(1.0)
    assert selig[0, 1] == pytest.approx(0.0, abs=1e-9)
    le = selig[100]
    assert le[0] == pytest.approx(0.0, abs=1e-12)
    assert le[1] == pytest.approx(0.0, abs=1e-12)
    assert selig[-1, 0] == pytest.approx(1.0)
    assert selig[-1, 1] == pytest.approx(0.0, abs=1e-9)

    # Upper leg goes TE -> LE (x decreasing), lower leg LE -> TE (x increasing).
    assert np.all(np.diff(selig[:101, 0]) <= 1e-12)
    assert np.all(np.diff(selig[100:, 0]) >= -1e-12)
    assert np.all(selig[:100, 1] >= -1e-9)   # upper leg above chord
    assert np.all(selig[101:, 1] <= 1e-9)    # lower leg below chord


def test_symmetric_section_has_zero_camber():
    upper, lower = naca4(m=0.0, p=0.0, t=0.12)
    g = normalize_airfoil(upper, lower)
    assert g.max_camber_pct == pytest.approx(0.0, abs=1e-6)
    assert g.max_thickness_pct == pytest.approx(12.0, abs=0.1)


def test_accepts_arbitrary_units_and_unsorted_points():
    upper, lower = naca4(m=0.03, p=0.4, t=0.15)
    # Normalise chord from percent to 0..1 and shuffle point order.
    u = [(x / 100.0, y / 100.0) for x, y in upper][::-1]
    l = [(x / 100.0, y / 100.0) for x, y in lower][::-1]
    g = normalize_airfoil(u, l)
    assert g.max_thickness_pct == pytest.approx(15.0, abs=0.1)
    assert g.max_camber_pct == pytest.approx(3.0, abs=0.1)
    assert g.selig[0, 0] == pytest.approx(1.0)
    assert g.selig[-1, 0] == pytest.approx(1.0)


def test_swapped_surface_flags_are_corrected():
    upper, lower = naca4(m=0.02, p=0.4, t=0.12)
    g = normalize_airfoil(lower, upper)  # flags swapped on purpose
    assert g.max_thickness_pct == pytest.approx(12.0, abs=0.1)
    assert g.max_camber_pct == pytest.approx(2.0, abs=0.1)


def test_open_trailing_edge_gap_is_reported():
    upper, lower = naca4(m=0.0, p=0.0, t=0.12)
    # Displace the trailing edges vertically to create a 1% chord gap,
    # keeping the TE midpoint on the chord line.
    upper = [(x, y + 0.5) if x > 99.9 else (x, y) for x, y in upper]
    lower = [(x, y - 0.5) if x > 99.9 else (x, y) for x, y in lower]
    g = normalize_airfoil(upper, lower, n_side=100)
    # Cosine grid endpoint should pick up the displaced TE points.
    assert g.te_gap_pct == pytest.approx(1.0, abs=0.15)


def test_invalid_surface_raises():
    with pytest.raises(ValueError):
        normalize_airfoil([(0.0, 0.0)], [(0.0, 0.0), (100.0, 0.0)])


