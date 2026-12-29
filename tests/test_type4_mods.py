"""Type 4 advanced polar setting geometry modification tests."""

from __future__ import annotations

import numpy as np
import pytest

from src import geometry as g


def base(m=2.0, p=4.0, t=12.0):
    return g.generate_naca4(m, p, t)


def test_set_max_thickness_and_camber_targets():
    geom = base()
    thick = g.set_max_thickness(geom, 15.0)
    assert thick.max_thickness_pct == pytest.approx(15.0, abs=0.05)
    assert thick.max_camber_pct == pytest.approx(geom.max_camber_pct, abs=0.02)

    camber = g.set_max_camber(geom, 3.0)
    assert camber.max_camber_pct == pytest.approx(3.0, abs=0.05)
    assert camber.max_thickness_pct == pytest.approx(geom.max_thickness_pct, abs=0.05)

    sym = base(0.0, 4.0, 12.0)
    assert sym.max_camber_pct == pytest.approx(0.0, abs=1e-6)
    added = g.set_max_camber(sym, 2.0)
    assert added.max_camber_pct == pytest.approx(2.0, abs=0.05)
    assert added.max_camber_x_pct == pytest.approx(40.0, abs=1.5)
    assert added.max_thickness_pct == pytest.approx(12.0, abs=0.05)

    with pytest.raises(ValueError):
        g.set_max_thickness(geom, 0.0)
    with pytest.raises(ValueError):
        g.set_max_camber(geom, -1.0)


def test_thickness_and_camber_peak_locations_move():
    geom = base()
    moved = g.set_max_thickness_location(geom, 40.0)
    assert moved.max_thickness_x_pct == pytest.approx(40.0, abs=2.5)
    assert moved.max_thickness_pct == pytest.approx(geom.max_thickness_pct, abs=0.3)

    cm = g.set_max_camber_location(geom, 30.0)
    assert cm.max_camber_x_pct == pytest.approx(30.0, abs=2.5)
    assert cm.max_camber_pct == pytest.approx(geom.max_camber_pct, abs=0.15)

    with pytest.raises(ValueError):
        g.set_max_thickness_location(geom, 0.0)
    with pytest.raises(ValueError):
        g.set_max_camber_location(geom, 100.0)


def test_leading_edge_radius_scaling_and_blending():
    geom = base(0.0, 4.0, 12.0)
    same = g.scale_leading_edge_radius(geom, 100.0, 10.0)
    assert np.allclose(same.selig, geom.selig, atol=1e-12)
    bigger = g.scale_leading_edge_radius(geom, 400.0, 10.0)   # sqrt(4) = 2x thickness near LE
    # Near-nose thickness roughly doubles; far aft unchanged.
    idx_near = int(np.argmin(np.abs(geom.x - 0.01)))
    t0 = geom.y_upper[idx_near] - geom.y_lower[idx_near]
    t1 = bigger.y_upper[idx_near] - bigger.y_lower[idx_near]
    blend_factor = 1.0 + (2.0 - 1.0) * (1.0 - geom.x[idx_near] / 0.10)
    assert t1 == pytest.approx(t0 * blend_factor, rel=1e-6)
    idx_aft = int(np.argmin(np.abs(geom.x - 0.5)))
    assert (bigger.y_upper[idx_aft] - bigger.y_lower[idx_aft]) == pytest.approx(
        geom.y_upper[idx_aft] - geom.y_lower[idx_aft], abs=1e-9
    )
    with pytest.raises(ValueError):
        g.scale_leading_edge_radius(geom, 0.0, 10.0)


def test_trailing_edge_thickness_blend():
    geom = base(0.0, 4.0, 12.0)
    assert geom.te_gap_pct == pytest.approx(0.0, abs=1e-6)
    te = g.set_trailing_edge_thickness(geom, 1.0, 40.0)
    assert te.te_gap_pct == pytest.approx(1.0, abs=1e-6)
    # Near the leading edge nothing changes; over the last 40 % chord a wedge opens.
    assert te.y_upper[5] == pytest.approx(geom.y_upper[5], abs=1e-12)
    idx = int(np.argmin(np.abs(geom.x - 0.8)))     # start of blend
    assert te.y_upper[idx] - te.y_lower[idx] == pytest.approx(
        geom.y_upper[idx] - geom.y_lower[idx], abs=0.01
    )
    with pytest.raises(ValueError):
        g.set_trailing_edge_thickness(geom, -1.0, 40.0)


def test_flap_deflection_moves_trailing_edge_down():
    geom = base(0.0, 4.0, 12.0)
    same = g.deflect_flap(geom, 0.0, 20.0)
    assert np.allclose(same.selig, geom.selig, atol=1e-12)
    up = g.deflect_flap(geom, 10.0, 20.0)       # positive = down
    # Trailing edge of the deflected section sits clearly below the original chord line.
    te_mid_y = 0.5 * (up.y_upper[-1] + up.y_lower[-1])
    assert te_mid_y < -0.01
    # Leading half remains essentially unchanged in shape/thickness.
    idx = int(np.argmin(np.abs(up.x - 0.1)))
    ref = int(np.argmin(np.abs(geom.x - 0.1)))
    assert (up.y_upper[idx] - up.y_lower[idx]) == pytest.approx(
        geom.y_upper[ref] - geom.y_lower[ref], abs=0.02
    )
    down_neg = g.deflect_flap(geom, -10.0, 20.0)
    assert 0.5 * (down_neg.y_upper[-1] + down_neg.y_lower[-1]) > 0.01
    with pytest.raises(ValueError):
        g.deflect_flap(geom, 10.0, 0.0)


def test_type4_plan_suffix_and_turbulator_fractions():
    from src.polar_dialog import Type4PolarPlan, type4_plan_suffix

    plain = Type4PolarPlan(airfoil_id=1)
    assert not plain.has_modifications
    assert plain.xtr_top() is None and plain.xtr_bottom() is None
    assert type4_plan_suffix(plain) == ""

    plan = Type4PolarPlan(
        airfoil_id=1, reynolds=100000.0,
        turb_upper=True, turb_upper_pct=20.0,
        turb_lower=True, turb_lower_pct=35.0,
        mod_thickness_pct=10.0, mod_thickness_pos_pct=30.0,
        mod_camber_pct=2.0, mod_camber_pos_pct=30.0,
        mod_le_radius_pct=120.0, mod_le_blend_pct=10.0,
        mod_te_thickness_pct=0.5, mod_te_blend_pct=40.0,
        mod_flap_deg=3.0, mod_flap_hinge_pct=20.0,
    )
    assert plan.has_modifications
    assert plan.xtr_top() == pytest.approx(0.20)
    assert plan.xtr_bottom() == pytest.approx(0.35)
    suffix = type4_plan_suffix(plan)
    for token in (
        "upper turb. at 20.00%", "lower turb. at 35.00%",
        "max thick. 10.00%", "max thick. point 30.00%",
        "max camber 2.00%", "max camber point 30.00%",
        "leading edge radius 120.00%", "(blend 10.00%)",
        "trailing edge 0.50%", "(blend 40.00%)",
        "flap 3.00°", "hinge 20.00%",
    ):
        assert token in suffix


def test_xfoil_script_turbulator_xtr_positions():
    from src.polars import build_xfoil_polar_script

    script = build_xfoil_polar_script(
        "airfoil.dat", reynolds=100000, mach=0.0, ncrit=9.0,
        alpha_start=-8, alpha_end=13, alpha_step=0.5,
        xtr_top=0.2, xtr_bottom=0.3,
    )
    assert "XTR\n0.2\n0.3\n\n" in script
    both_free = build_xfoil_polar_script(
        "airfoil.dat", reynolds=100000, xtr_top=None, xtr_bottom=None,
    )
    assert "XTR" not in both_free
    one_sided = build_xfoil_polar_script(
        "airfoil.dat", reynolds=100000, xtr_top=0.25,
    )
    assert "XTR\n0.25\n1\n\n" in one_sided
    with pytest.raises(ValueError):
        build_xfoil_polar_script("airfoil.dat", reynolds=100000, xtr_top=0.0)
    with pytest.raises(ValueError):
        build_xfoil_polar_script("airfoil.dat", reynolds=100000, xtr_bottom=1.2)


def test_apply_type4_combines_all_modifications():
    geom = base()
    out = g.apply_type4_modifications(
        geom,
        thickness_pct=14.0,
        thickness_pos_pct=35.0,
        camber_pct=2.5,
        camber_pos_pct=35.0,
        le_radius_pct=150.0,
        le_blend_pct=10.0,
        te_thickness_pct=0.5,
        te_blend_pct=30.0,
        flap_deg=5.0,
        flap_hinge_pct=25.0,
    )
    assert out.selig.shape == (201, 2)
    assert out.max_thickness_pct == pytest.approx(14.0, abs=0.8)
    assert out.max_camber_pct == pytest.approx(2.5, abs=0.3)
    assert out.te_gap_pct == pytest.approx(0.5, abs=0.25)
    plain = g.apply_type4_modifications(geom)
    assert np.allclose(plain.selig, geom.selig, atol=1e-12)
