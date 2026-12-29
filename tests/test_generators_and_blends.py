"""Phase 3A pure-geometry tests: NACA generators, adjustment, blends, roughness."""

from __future__ import annotations

import numpy as np
import pytest

from src import geometry as g


def test_generate_naca4_2412_metrics_and_identity():
    geom = g.generate_naca4(2.0, 4.0, 12.0)
    assert geom.selig.shape == (201, 2)
    assert geom.max_thickness_pct == pytest.approx(12.0, abs=0.05)
    assert geom.max_thickness_x_pct == pytest.approx(30.0, abs=1.0)
    assert geom.max_camber_pct == pytest.approx(2.0, abs=0.05)
    assert geom.max_camber_x_pct == pytest.approx(40.0, abs=1.0)
    assert geom.te_gap_pct == pytest.approx(0.0, abs=1e-9)
    assert geom.selig[0, 0] == pytest.approx(1.0)
    assert geom.selig[-1, 0] == pytest.approx(1.0)
    assert geom.selig[100, 0] == pytest.approx(0.0, abs=1e-12)

    sym = g.generate_naca4(0.0, 4.0, 12.0)
    assert sym.max_camber_pct == pytest.approx(0.0, abs=1e-9)
    assert sym.max_thickness_pct == pytest.approx(12.0, abs=0.05)

    with pytest.raises(ValueError):
        g.generate_naca4(-1.0, 4.0, 12.0)
    with pytest.raises(ValueError):
        g.generate_naca4(2.0, 4.0, 99.0)
    with pytest.raises(ValueError):
        g.generate_naca4(2.0, 0.0, 12.0)


def test_generate_naca5_23012_and_validation():
    geom = g.generate_naca5("23012")
    assert geom.selig.shape == (201, 2)
    assert geom.max_thickness_pct == pytest.approx(12.0, abs=0.05)
    assert geom.max_thickness_x_pct == pytest.approx(30.0, abs=1.5)
    # Standard NACA 23012 has ~1.8 % camber near 12–15 % chord.
    assert 1.5 <= geom.max_camber_pct <= 2.1
    assert 9.0 <= geom.max_camber_x_pct <= 16.0
    assert geom.te_gap_pct == pytest.approx(0.0, abs=1e-9)

    thicker = g.generate_naca5("23020")
    assert thicker.max_thickness_pct == pytest.approx(20.0, abs=0.1)

    for bad in ("2301", "230123", "abcde", "03012", "23999"):
        with pytest.raises(ValueError):
            g.generate_naca5(bad)


def _tilted_selig(geom: g.NormalizedAirfoil, angle_deg=12.0, scale=3.5, shift=(2.0, 0.7)) -> np.ndarray:
    a = np.radians(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    arr = (geom.selig * scale) @ R.T + np.array(shift)
    return arr


def test_adjust_coordinates_auto_derotates_and_aligns():
    base = g.generate_naca4(2.0, 4.0, 12.0)
    tilted = _tilted_selig(base, angle_deg=12.0)
    adjusted = g.adjust_coordinates(tilted)
    assert adjusted.selig.shape == (201, 2)
    assert adjusted.max_thickness_pct == pytest.approx(base.max_thickness_pct, abs=0.2)
    assert adjusted.max_camber_pct == pytest.approx(base.max_camber_pct, abs=0.15)
    # Leading edge at origin, trailing-edge midpoint on y = 0.
    assert adjusted.selig[100, 0] == pytest.approx(0.0, abs=1e-9)
    assert adjusted.selig[100, 1] == pytest.approx(0.0, abs=1e-9)
    assert adjusted.selig[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert adjusted.selig[-1, 0] == pytest.approx(1.0, abs=1e-6)
    te_mid_y = 0.5 * (adjusted.selig[0, 1] + adjusted.selig[-1, 1])
    assert te_mid_y == pytest.approx(0.0, abs=1e-9)

    # Also accepts a NormalizedAirfoil (already aligned → identity within tolerance).
    again = g.adjust_coordinates(base)
    assert np.allclose(again.selig, base.selig, atol=1e-9)


def test_import_adjust_chord_toggle_changes_orientation(bool_check=True):
    base = g.generate_naca4(0.0, 4.0, 12.0)
    tilted = _tilted_selig(base, angle_deg=12.0)
    i_le = int(np.argmin(tilted[:, 0]))
    upper_pts = [tuple(p) for p in tilted[: i_le + 1]]
    lower_pts = [tuple(p) for p in tilted[i_le:]]

    adjusted = g.normalize_airfoil(upper_pts, lower_pts, adjust_chord=True)
    raw = g.normalize_airfoil(upper_pts, lower_pts, adjust_chord=False)
    adj_te = 0.5 * (adjusted.y_upper[-1] + adjusted.y_lower[-1])
    raw_te = 0.5 * (raw.y_upper[-1] + raw.y_lower[-1])
    assert adj_te == pytest.approx(0.0, abs=1e-9)
    assert abs(raw_te) > 0.05           # chord line is still tilted when adjustment is off
    assert raw.x[-1] == pytest.approx(1.0, abs=1e-9)
    assert raw.selig.shape == (201, 2)
    assert adjusted.max_thickness_pct == pytest.approx(12.0, abs=0.2)


def test_repanel_airfoil_node_count_and_metrics():
    base = g.generate_naca4(2.0, 4.0, 12.0)
    rep = g.repanel_airfoil(base, n_side=60)
    assert rep.selig.shape == (121, 2)
    assert rep.max_thickness_pct == pytest.approx(base.max_thickness_pct, abs=0.05)
    assert rep.max_camber_pct == pytest.approx(base.max_camber_pct, abs=0.05)
    with pytest.raises(ValueError):
        g.repanel_airfoil(base, n_side=4)


def test_control_point_rebuild_roundtrip():
    base = g.generate_naca4(2.0, 4.0, 12.0)
    xc = np.array([0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])
    yu = np.interp(xc, base.x, base.y_upper)
    yl = np.interp(xc, base.x, base.y_lower)
    rebuilt = g.airfoil_from_control_points(xc, yu, yl)
    assert rebuilt.max_thickness_pct == pytest.approx(base.max_thickness_pct, abs=0.1)
    assert rebuilt.max_camber_pct == pytest.approx(base.max_camber_pct, abs=0.1)

    # Dragging one control point changes the result.
    yu2 = yu.copy()
    yu2[6] += 0.02
    changed = g.airfoil_from_control_points(xc, yu2, yl)
    assert changed.max_thickness_pct > base.max_thickness_pct + 0.5

    with pytest.raises(ValueError):
        g.airfoil_from_control_points(xc[:-1], yu[:-1], yl[:-1])
    with pytest.raises(ValueError):
        g.airfoil_from_control_points(xc, yu, yl + np.nan)


def test_thickness_camber_rebuild_roundtrip_and_drag():
    base = g.generate_naca4(2.0, 4.0, 12.0)
    xc = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    t = np.interp(xc, base.x, base.y_upper - base.y_lower)
    c = np.interp(xc, base.x, 0.5 * (base.y_upper + base.y_lower))
    rebuilt = g.airfoil_from_thickness_camber(xc, t, c)
    assert rebuilt.max_thickness_pct == pytest.approx(base.max_thickness_pct, abs=0.1)
    assert rebuilt.max_camber_pct == pytest.approx(base.max_camber_pct, abs=0.1)

    # Add camber without touching thickness.
    c2 = c.copy()
    c2[5] += 0.02
    more_camber = g.airfoil_from_thickness_camber(xc, t, c2)
    assert more_camber.max_camber_pct > base.max_camber_pct + 1.0
    assert more_camber.max_thickness_pct == pytest.approx(base.max_thickness_pct, abs=0.1)

    with pytest.raises(ValueError):
        g.airfoil_from_thickness_camber(xc, t - 0.5, c)


def test_linear_blend_and_combinations():
    a = g.generate_naca4(2.0, 4.0, 12.0)   # NACA 2412
    b = g.generate_naca4(0.0, 4.0, 16.0)   # NACA 0016
    assert np.allclose(g.blend_airfoils(a, b, 0.0).selig, a.selig)
    assert np.allclose(g.blend_airfoils(a, b, 1.0).selig, b.selig)
    mid = g.blend_airfoils(a, b, 0.5)
    assert mid.max_thickness_pct == pytest.approx(14.0, abs=0.15)
    assert mid.max_camber_pct == pytest.approx(1.0, abs=0.1)
    with pytest.raises(ValueError):
        g.blend_airfoils(a, b, 1.5)

    # Upper from A + lower from B.
    parts = g.combine_upper_lower(a, b)
    assert np.allclose(parts.y_upper, a.y_upper)
    assert np.allclose(parts.y_lower, b.y_lower)
    assert np.allclose(g.combine_upper_lower(a, a).selig, a.selig)

    # Thickness envelope of A + camber line of B.
    tc = g.combine_thickness_camber(a, b)
    assert np.allclose(tc.y_upper - tc.y_lower, a.y_upper - a.y_lower)
    assert np.allclose(0.5 * (tc.y_upper + tc.y_lower), 0.5 * (b.y_upper + b.y_lower))
    assert tc.max_thickness_pct == pytest.approx(a.max_thickness_pct, abs=1e-6)
    assert tc.max_camber_pct == pytest.approx(0.0, abs=1e-6)


def test_front_rear_mix_values_and_smooth_transition():
    a = g.generate_naca4(0.0, 4.0, 12.0)   # symmetric 12%
    b = g.generate_naca4(4.0, 4.0, 18.0)   # cambered 18%
    assert np.allclose(g.blend_front_rear(a, b, 0.0, 0.0).selig, a.selig, atol=1e-12)
    assert np.allclose(g.blend_front_rear(a, b, 100.0, 100.0).selig, b.selig, atol=1e-12)

    mixed = g.blend_front_rear(a, b, 0.0, 100.0)
    # LE uses A (weight 0), TE uses B (weight 1).
    assert mixed.y_upper[0] == pytest.approx(a.y_upper[0], abs=1e-9)
    assert mixed.y_lower[0] == pytest.approx(a.y_lower[0], abs=1e-9)
    assert mixed.y_upper[-1] == pytest.approx(b.y_upper[-1], abs=1e-9)
    assert mixed.y_lower[-1] == pytest.approx(b.y_lower[-1], abs=1e-9)
    # Mid-chord weight is 0.5 (smoothstep(0.5) = 0.5).
    im = 50
    assert mixed.y_upper[im] == pytest.approx(0.5 * (a.y_upper[im] + b.y_upper[im]), abs=1e-9)
    with pytest.raises(ValueError):
        g.blend_front_rear(a, b, -5.0, 50.0)


def test_upper_lower_and_shape_camber_mixes():
    a = g.generate_naca4(2.0, 4.0, 12.0)
    b = g.generate_naca4(4.0, 4.0, 18.0)

    ul = g.blend_upper_lower(a, b, 0.0, 100.0)
    assert np.allclose(ul.y_upper, a.y_upper)
    assert np.allclose(ul.y_lower, b.y_lower)
    half = g.blend_upper_lower(a, b, 50.0, 50.0)
    assert np.allclose(half.selig, g.blend_airfoils(a, b, 0.5).selig)

    sc = g.blend_shape_camber(a, b, 0.0, 100.0)
    assert np.allclose(sc.y_upper - sc.y_lower, a.y_upper - a.y_lower, atol=1e-9)
    assert np.allclose(0.5 * (sc.y_upper + sc.y_lower), 0.5 * (b.y_upper + b.y_lower), atol=1e-9)
    with pytest.raises(ValueError):
        g.blend_upper_lower(a, b, 50.0, 120.0)
    with pytest.raises(ValueError):
        g.blend_shape_camber(a, b, -1.0, 50.0)


def _rough_noise_airfoil(base: g.NormalizedAirfoil, amp=0.0025) -> g.NormalizedAirfoil:
    """Add three localized Gaussian bumps to both surfaces (roughness spikes)."""
    idx = np.arange(base.x.size, dtype=float)
    noise = np.zeros_like(base.x)
    for center in (25.0, 45.0, 65.0):
        noise += amp * np.exp(-0.5 * ((idx - center) / 0.9) ** 2)
    return g.pack_normalized(base.x, base.y_upper + noise, base.y_lower - 0.7 * noise)


def test_roughness_report_spikes_and_smoothing():
    base = g.generate_naca4(0.0, 4.0, 12.0)
    rough = _rough_noise_airfoil(base, amp=0.0025)
    rep_smooth = g.roughness_report(base)
    rep_rough = g.roughness_report(rough)
    assert rep_smooth.total_roughness < rep_rough.total_roughness
    assert rep_rough.upper_curvature.shape == base.x.shape
    assert rep_rough.roughness_x.shape == (base.x.size - 2,)
    assert rep_rough.upper_roughness_curve.shape == (base.x.size - 2,)
    n_before = len(rep_rough.upper_spikes) + len(rep_rough.lower_spikes)
    n_smooth = len(rep_smooth.upper_spikes) + len(rep_smooth.lower_spikes)
    assert n_before > 0
    assert n_before > n_smooth

    # Savitzky-Golay smoothing reduces roughness/spikes and pins LE/TE.
    sg = g.smooth_airfoil(rough, method="savgol", window=11, polyorder=3, passes=2)
    rep_sg = g.roughness_report(sg)
    assert rep_sg.total_roughness < rep_rough.total_roughness * 0.5
    assert len(rep_sg.upper_spikes) + len(rep_sg.lower_spikes) < n_before
    assert sg.y_upper[0] == pytest.approx(rough.y_upper[0], abs=1e-15)
    assert sg.y_upper[-1] == pytest.approx(rough.y_upper[-1], abs=1e-15)
    assert sg.y_lower[0] == pytest.approx(rough.y_lower[0], abs=1e-15)
    assert sg.y_lower[-1] == pytest.approx(rough.y_lower[-1], abs=1e-15)
    assert sg.max_thickness_pct == pytest.approx(base.max_thickness_pct, abs=0.15)

    # Spline smoothing also reduces roughness.
    sp = g.smooth_airfoil(rough, method="spline", smoothing=0.00005)
    assert g.roughness_report(sp).total_roughness < rep_rough.total_roughness
    assert sp.y_upper[0] == pytest.approx(rough.y_upper[0], abs=1e-15)
    assert sp.y_upper[-1] == pytest.approx(rough.y_upper[-1], abs=1e-15)

    # Panel-distribution smoothing (3-point filter) reduces roughness too.
    pp = g.smooth_panel_distribution(rough, strength=0.8, passes=2)
    assert g.roughness_report(pp).total_roughness < rep_rough.total_roughness

    with pytest.raises(ValueError):
        g.smooth_airfoil(base, method="nope")
    with pytest.raises(ValueError):
        g.savgol_smooth_airfoil(base, window=10)
    with pytest.raises(ValueError):
        g.savgol_smooth_airfoil(base, window=5, polyorder=5)
    with pytest.raises(ValueError):
        g.spline_smooth_airfoil(base, smoothing=-1.0)
    with pytest.raises(ValueError):
        g.curvature_along_spline(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
