"""Unit tests for geometry modification functions (Process > Modify airfoil)."""

from __future__ import annotations

import numpy as np
import pytest

from src.geometry import (
    NormalizedAirfoil,
    modify_airfoil,
    normalize_airfoil,
    pack_normalized,
    scale_camber,
    scale_thickness,
    set_trailing_edge_gap,
    smooth_surfaces,
)


def naca4(m: float, p: float, t: float, n: int = 120):
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
    return list(zip(x * 100.0, (yc + yt) * 100.0)), list(zip(x * 100.0, (yc - yt) * 100.0))


def base(m=0.02, p=0.4, t=0.12) -> NormalizedAirfoil:
    upper, lower = naca4(m, p, t)
    return normalize_airfoil(upper, lower)


def test_scale_thickness_multiplies_max_thickness_and_keeps_camber():
    g = base()
    g2 = modify_airfoil(g, thickness_scale_pct=120.0)
    assert g2.max_thickness_pct == pytest.approx(g.max_thickness_pct * 1.2, rel=1e-9)
    assert g2.max_camber_pct == pytest.approx(g.max_camber_pct, abs=1e-9)
    assert g2.max_camber_x_pct == pytest.approx(g.max_camber_x_pct, abs=1e-9)
    assert g2.max_thickness_x_pct == pytest.approx(g.max_thickness_x_pct, rel=1e-6)
    # Mean camber line is unchanged pointwise.
    assert np.allclose(
        0.5 * (g2.y_upper + g2.y_lower), 0.5 * (g.y_upper + g.y_lower), atol=1e-12
    )
    # Default call is the identity.
    same = modify_airfoil(g)
    assert np.allclose(same.selig, g.selig, atol=1e-15)


def test_scale_camber_multiplies_camber_and_keeps_thickness():
    g = base()
    g2 = modify_airfoil(g, camber_scale_pct=50.0)
    assert g2.max_camber_pct == pytest.approx(g.max_camber_pct * 0.5, rel=1e-9)
    assert g2.max_thickness_pct == pytest.approx(g.max_thickness_pct, rel=1e-9)
    assert g2.max_thickness_x_pct == pytest.approx(g.max_thickness_x_pct, rel=1e-9)
    # Local thickness is unchanged pointwise.
    assert np.allclose(g2.y_upper - g2.y_lower, g.y_upper - g.y_lower, atol=1e-12)
    # Zero camber turns NACA 2412 into its symmetric 0012 counterpart.
    sym = modify_airfoil(g, camber_scale_pct=0.0)
    assert sym.max_camber_pct == pytest.approx(0.0, abs=1e-9)
    assert sym.max_thickness_pct == pytest.approx(g.max_thickness_pct, rel=1e-9)


def test_trailing_edge_gap_can_be_opened_and_closed():
    g = base(m=0.0, p=0.0, t=0.12)
    assert g.te_gap_pct == pytest.approx(0.0, abs=1e-9)

    opened = modify_airfoil(g, te_gap_pct=1.0)
    assert opened.te_gap_pct == pytest.approx(1.0, abs=1e-9)
    assert opened.y_upper[-1] == pytest.approx(+0.005, abs=1e-9)
    assert opened.y_lower[-1] == pytest.approx(-0.005, abs=1e-9)
    # Leading edge stays pinned at (0, 0); TE midpoint stays on the chord line.
    assert opened.y_upper[0] == pytest.approx(0.0, abs=1e-12)
    assert opened.y_lower[0] == pytest.approx(0.0, abs=1e-12)
    assert opened.y_upper[-1] + opened.y_lower[-1] == pytest.approx(0.0, abs=1e-12)

    closed = modify_airfoil(opened, te_gap_pct=0.0)
    assert closed.te_gap_pct == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(closed.selig, g.selig, atol=1e-9)


def test_smoothing_reduces_roughness_and_pins_endpoints():
    g = base(m=0.0, p=0.0, t=0.12)
    noise = np.zeros_like(g.x)
    # Alternating noise on interior points only (does not touch LE/TE).
    noise[1:-1] = 0.002 * np.where(np.arange(1, len(g.x) - 1) % 2 == 0, 1.0, -1.0)
    rough = pack_normalized(g.x, g.y_upper + noise, g.y_lower + noise)

    def roughness(geom: NormalizedAirfoil) -> float:
        return float(np.mean(np.abs(np.diff(geom.y_upper, n=2))))

    smooth = modify_airfoil(rough, smooth_strength=1.0, smooth_passes=4)
    assert roughness(smooth) < roughness(rough) * 0.6
    # Endpoints (LE and TE) are preserved exactly by the smoothing step.
    assert smooth.y_upper[0] == pytest.approx(rough.y_upper[0], abs=1e-15)
    assert smooth.y_upper[-1] == pytest.approx(rough.y_upper[-1], abs=1e-15)
    assert smooth.y_lower[0] == pytest.approx(rough.y_lower[0], abs=1e-15)
    assert smooth.y_lower[-1] == pytest.approx(rough.y_lower[-1], abs=1e-15)
    assert smooth.max_thickness_pct == pytest.approx(g.max_thickness_pct, abs=0.1)

    # passes=0 is a no-op.
    untouched = modify_airfoil(rough, smooth_strength=1.0, smooth_passes=0)
    assert np.allclose(untouched.selig, rough.selig, atol=1e-15)


def test_modify_combines_all_operations_and_returns_valid_selig():
    g = base()
    out = modify_airfoil(
        g,
        thickness_scale_pct=110.0,
        camber_scale_pct=80.0,
        te_gap_pct=0.5,
        smooth_strength=0.5,
        smooth_passes=1,
    )
    assert isinstance(out, NormalizedAirfoil)
    assert out.selig.shape == g.selig.shape == (201, 2)
    assert np.allclose(out.x, g.x)
    assert out.selig[0, 0] == pytest.approx(1.0)
    assert out.selig[-1, 0] == pytest.approx(1.0)
    assert out.selig[100, 0] == pytest.approx(0.0, abs=1e-12)
    assert out.te_gap_pct == pytest.approx(0.5, abs=1e-9)
    assert out.max_thickness_pct > g.max_thickness_pct          # +10% (minus a hair from smoothing)
    assert out.max_camber_pct < g.max_camber_pct                # 80% camber


def test_modify_airfoil_moves_thickness_and_camber_peak_positions():
    g = base()
    # Move the thickness peak only: camber line (value + position) is untouched.
    t = modify_airfoil(g, thickness_pos_pct=45.0)
    assert t.max_thickness_x_pct == pytest.approx(45.0, abs=1.5)
    assert t.max_thickness_pct == pytest.approx(g.max_thickness_pct, rel=0.005)
    assert t.max_camber_pct == pytest.approx(g.max_camber_pct, rel=1e-6)
    assert t.max_camber_x_pct == pytest.approx(g.max_camber_x_pct, abs=1e-6)

    # Move the camber peak only: thickness distribution is untouched.
    c = modify_airfoil(g, camber_pos_pct=25.0)
    assert c.max_camber_x_pct == pytest.approx(25.0, abs=1.5)
    assert c.max_camber_pct == pytest.approx(g.max_camber_pct, rel=0.005)
    assert c.max_thickness_pct == pytest.approx(g.max_thickness_pct, rel=1e-6)
    assert c.max_thickness_x_pct == pytest.approx(g.max_thickness_x_pct, abs=1e-6)

    # Both targets plus scaling and TE gap are honoured together.
    both = modify_airfoil(
        g,
        thickness_scale_pct=110.0,
        camber_scale_pct=120.0,
        thickness_pos_pct=20.0,
        camber_pos_pct=60.0,
        te_gap_pct=0.5,
    )
    assert both.max_thickness_x_pct == pytest.approx(20.0, abs=1.5)
    assert both.max_camber_x_pct == pytest.approx(60.0, abs=2.0)
    assert both.max_thickness_pct == pytest.approx(g.max_thickness_pct * 1.1, rel=0.02)
    assert both.max_camber_pct == pytest.approx(g.max_camber_pct * 1.2, rel=0.02)
    assert both.te_gap_pct == pytest.approx(0.5, abs=1e-6)
    assert both.selig.shape == g.selig.shape == (201, 2)

    # A symmetric section has no camber to move: the request is a no-op.
    sym = base(m=0.0, p=0.0, t=0.12)
    same = modify_airfoil(sym, camber_pos_pct=25.0)
    assert np.allclose(same.selig, sym.selig, atol=1e-12)

    with pytest.raises(ValueError):
        modify_airfoil(g, thickness_pos_pct=0.0)
    with pytest.raises(ValueError):
        modify_airfoil(g, thickness_pos_pct=100.0)
    with pytest.raises(ValueError):
        modify_airfoil(g, camber_pos_pct=0.5)
    with pytest.raises(ValueError):
        modify_airfoil(g, camber_pos_pct=99.5)


def test_modification_rejects_invalid_parameters():
    g = base()
    with pytest.raises(ValueError):
        modify_airfoil(g, thickness_scale_pct=0.0)
    with pytest.raises(ValueError):
        modify_airfoil(g, thickness_scale_pct=-5.0)
    with pytest.raises(ValueError):
        modify_airfoil(g, camber_scale_pct=-1.0)
    with pytest.raises(ValueError):
        modify_airfoil(g, te_gap_pct=-0.1)
    with pytest.raises(ValueError):
        modify_airfoil(g, smooth_strength=1.5, smooth_passes=1)
    with pytest.raises(ValueError):
        modify_airfoil(g, smooth_passes=-1)
    with pytest.raises(ValueError):
        scale_thickness(g.y_upper, g.y_lower, 0.0)
    with pytest.raises(ValueError):
        scale_camber(g.y_upper, g.y_lower, -0.5)
    with pytest.raises(ValueError):
        set_trailing_edge_gap(g.x, g.y_upper, g.y_lower, -1.0)
    with pytest.raises(ValueError):
        smooth_surfaces(g.y_upper, g.y_lower, strength=2.0, passes=1)
