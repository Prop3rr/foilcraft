"""Phase 3B pure rib/template CAD geometry tests (src.rib_geometry)."""

from __future__ import annotations

import copy
import json
import math

import ezdxf
import numpy as np
import pytest

from src import rib_geometry as rg
from src.geometry import generate_naca4, pack_normalized


def base_geom():
    return generate_naca4(2.0, 4.0, 12.0)


def flat_geom():
    grid = np.linspace(0.0, 1.0, 51)
    return pack_normalized(grid, np.full_like(grid, 0.06), np.full_like(grid, -0.06))


def comprehensive_settings() -> rg.RibSettings:
    s = rg.default_rib_settings("NACA 2412")
    s.components.draw_leading_edge = True
    s.components.le_shape = "Shaped / Rounded"
    s.components.draw_trailing_edge = True
    # primary: upper/lower at 25%, upper at max thickness, lower at lowest point
    s.components.primary_spars[0].draw = True
    s.components.primary_spars[1].draw = True
    s.components.primary_spars[4].draw = True
    s.components.primary_spars[7].draw = True
    # one square + one circular extra spar
    s.components.extra_spars[0].draw = True
    s.components.extra_spars[3].draw = True
    s.components.extra_spars[3].shape = "Circular"
    for h in s.lightening_holes:
        h.draw = True
    s.building_tabs.draw = True
    s.template.draw = True
    return s


# --------------------------------------------------------------------------- #
# Defaults + layout basics
# --------------------------------------------------------------------------- #
def test_default_settings_match_phase3b_spec():
    s = rg.default_rib_settings("NACA 2412")
    assert s.chord_mm == pytest.approx(200.0)
    assert s.upper_skin_mm == pytest.approx(1.5) and s.lower_skin_mm == pytest.approx(1.5)
    assert s.drawing_thickness_mm == pytest.approx(0.2)
    assert s.draw_skin and s.draw_contour and s.draw_chord_line and s.math_interpolation and s.show_info
    assert len(s.components.primary_spars) == 8
    assert [p.x_pct for p in s.components.primary_spars[:4]] == [25.0, 25.0, 45.0, 45.0]
    assert [p.label for p in s.components.primary_spars[4:]] == [
        "Draw an upper spar at the rib max thickness",
        "Draw a lower spar at the rib max thickness",
        "Draw a spar on the highest point of the rib",
        "Draw a spar on the lowest point of the rib",
    ]
    assert len(s.components.extra_spars) == 20
    assert [round(e.x_pct, 2) for e in s.components.extra_spars[0::2]] == [
        10.0, 17.5, 25.0, 32.5, 40.0, 47.5, 55.0, 62.5, 70.0, 77.5
    ]
    assert [e.y_pct for e in s.components.extra_spars[:2]] == [100.0, 0.0]
    assert all(e.width_mm == 8.0 and e.height_mm == 8.0 and e.shape == "Square" and e.align for e in s.components.extra_spars)
    assert len(s.lightening_holes) == 7
    assert [h.x_pct for h in s.lightening_holes] == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    assert all(h.diameter_pct == 60.0 and h.y_pct == 50.0 for h in s.lightening_holes)
    assert s.building_tabs.building_type == "Supported by two tabs"
    assert (s.building_tabs.wl_pct, s.building_tabs.dl_pct, s.building_tabs.wt_pct, s.building_tabs.dt_pct) == (10.0, 5.0, 10.0, 5.0)
    assert s.building_tabs.h_mm == pytest.approx(10.0) and s.building_tabs.incidence_deg == 0.0
    assert (s.template.w1_mm, s.template.w2_mm, s.template.h_mm, s.template.station_lines) == (20.0, 20.0, 30.0, 10)


def test_build_default_layout_chord_and_scale():
    geom = base_geom()
    s = rg.default_rib_settings("NACA 2412")
    layout = rg.build_rib_layout(geom, s)
    assert layout.chord_mm == pytest.approx(200.0)
    assert layout.outer_upper.shape == (geom.x.size, 2)
    assert layout.outer_upper[-1, 0] == pytest.approx(200.0)
    thickness_mm = float(np.max(layout.outer_upper[:, 1] - layout.outer_lower[:, 1]))
    assert thickness_mm == pytest.approx(geom.max_thickness_pct / 100.0 * 200.0, rel=1e-3)
    assert np.allclose(layout.outer_closed[0], layout.outer_closed[-1])
    assert layout.draw_outer is True and layout.draw_skin is True
    assert layout.inner_closed is not None
    assert layout.spars == [] and layout.holes == [] and layout.tab_polygons == [] and layout.template is None
    assert layout.chord_line == ((0.0, 0.0), (200.0, 0.0))
    assert any("NACA 2412" in ln for ln in layout.info_lines)
    assert any("200.00 mm" in ln for ln in layout.info_lines)
    minx, miny, maxx, maxy = layout.bbox
    assert minx == pytest.approx(0.0, abs=0.05)
    assert maxx == pytest.approx(200.0, abs=0.05)
    assert maxy > 0.0 and miny < 0.0
    with pytest.raises(ValueError):
        rg.build_rib_layout(geom, rg.RibSettings(chord_mm=0.0))


def test_skin_is_inward_normal_offset_of_contours():
    geom = flat_geom()
    s = rg.default_rib_settings()
    s.chord_mm = 200.0
    s.upper_skin_mm = 1.5
    s.lower_skin_mm = 2.0
    layout = rg.build_rib_layout(geom, s)
    assert layout.inner_upper is not None and layout.inner_lower is not None
    # Flat plate: upper surface at +12 mm; inward offset 1.5 mm -> +10.5 mm.
    assert np.allclose(layout.outer_upper[:, 1], 12.0)
    assert np.allclose(layout.inner_upper[:, 1], 12.0 - 1.5, atol=1e-9)
    assert np.allclose(layout.outer_lower[:, 1], -12.0)
    assert np.allclose(layout.inner_lower[:, 1], -12.0 + 2.0, atol=1e-9)
    assert np.allclose(layout.inner_upper[:, 0], layout.outer_upper[:, 0])
    # On the real cambered airfoil the inward-offset skin curves are TRIMMED where
    # they meet each other at the LE/TE, and stay inside the outer contour.
    real = rg.build_rib_layout(base_geom(), rg.default_rib_settings())
    assert real.inner_upper is not None and real.inner_lower is not None
    # Trimmed upper/lower curves meet at the same leading/trailing points.
    assert np.allclose(real.inner_upper[0], real.inner_lower[0], atol=1e-9)
    assert np.allclose(real.inner_upper[-1], real.inner_lower[-1], atol=1e-9)
    assert real.inner_upper.shape[0] < real.outer_upper.shape[0]   # tails trimmed
    # The closed inner skin cut is a clean closed loop (no crossing tails past TE).
    assert np.allclose(real.inner_closed[0], real.inner_closed[-1])
    assert real.inner_closed[:, 0].max() < real.chord_mm
    for inner, outer, upper in ((real.inner_upper, real.outer_upper, True), (real.inner_lower, real.outer_lower, False)):
        outer_y = np.interp(inner[:, 0], outer[:, 0], outer[:, 1])
        if upper:
            assert np.all(inner[:, 1] < outer_y + 1e-9)
        else:
            assert np.all(inner[:, 1] > outer_y - 1e-9)
        assert inner[:, 0].min() >= -1e-9 and inner[:, 0].max() <= real.chord_mm + 1e-9

    # Thicker skin trims more aggressively and still closes at the meeting points.
    s_thick = rg.default_rib_settings()
    s_thick.upper_skin_mm = 3.0
    s_thick.lower_skin_mm = 3.0
    thick = rg.build_rib_layout(base_geom(), s_thick)
    assert thick.inner_upper is not None and thick.inner_lower is not None
    assert np.allclose(thick.inner_upper[0], thick.inner_lower[0], atol=1e-9)
    assert np.allclose(thick.inner_upper[-1], thick.inner_lower[-1], atol=1e-9)
    assert thick.inner_upper.shape[0] < real.inner_upper.shape[0]
    assert thick.inner_closed is not None and np.allclose(thick.inner_closed[0], thick.inner_closed[-1])

    # Skin thicker than the whole rib cannot produce an inner cut -> gracefully None.
    s_huge = rg.default_rib_settings()
    s_huge.upper_skin_mm = 500.0
    s_huge.lower_skin_mm = 500.0
    huge = rg.build_rib_layout(base_geom(), s_huge)
    assert huge.inner_upper is None and huge.inner_lower is None and huge.inner_closed is None

    s.draw_skin = False
    layout2 = rg.build_rib_layout(geom, s)
    assert layout2.inner_upper is None and layout2.inner_lower is None and layout2.inner_closed is None


def test_info_lines_toggle():
    s = rg.default_rib_settings("Test Airfoil")
    s.show_info = False
    assert rg.build_rib_layout(base_geom(), s).info_lines == []
    s.show_info = True
    lines = rg.build_rib_layout(base_geom(), s).info_lines
    assert lines[0] == "Test Airfoil" and len(lines) >= 2


# --------------------------------------------------------------------------- #
# LE / TE stock
# --------------------------------------------------------------------------- #
def test_leading_edge_shapes_and_trailing_edge_region():
    geom = base_geom()
    chord = 200.0
    for shape in rg.LE_SHAPES:
        s = rg.default_rib_settings()
        s.components.draw_leading_edge = True
        s.components.le_shape = shape
        s.components.wle_mm = 15.0
        s.components.hle_mm = 8.0
        s.components.draw_trailing_edge = True
        s.components.wte_mm = 30.0
        layout = rg.build_rib_layout(geom, s)
        assert len(layout.le_shapes) == 1 and len(layout.te_shapes) == 1
        le = layout.le_shapes[0]
        te = layout.te_shapes[0]
        assert np.allclose(le[0], le[-1]) and np.allclose(te[0], te[-1])
        assert le[:, 0].min() >= -1e-9 and le[:, 0].max() <= 15.0 + 1e-6
        assert te[:, 0].min() == pytest.approx(170.0, abs=1e-6)
        assert te[:, 0].max() == pytest.approx(200.0, abs=1e-6)
        if shape == "Triangular":
            assert le.shape[0] == 4  # 3 unique points + closing point
        elif shape == "Shaped / Rounded":
            # Height at x = wle reaches about hle.
            near_end = le[np.abs(le[:, 0] - 15.0) < 1e-6]
            assert near_end[:, 1].max() - near_end[:, 1].min() == pytest.approx(8.0, abs=0.05)
            assert le[:, 1].min() >= -12.0 and le[:, 1].max() <= 15.0
        else:
            assert np.allclose(le[0, 0], 0.0)
            assert le[:, 1].max() > 5.0

    # Disabled LE/TE produce nothing.
    layout = rg.build_rib_layout(geom, rg.default_rib_settings())
    assert layout.le_shapes == [] and layout.te_shapes == []


# --------------------------------------------------------------------------- #
# Spars
# --------------------------------------------------------------------------- #
def test_primary_spars_stations_sizes_and_alignment():
    geom = base_geom()
    chord = 200.0
    s = rg.default_rib_settings()
    for i in range(8):
        s.components.primary_spars[i].draw = True
    s.components.primary_spars[0].align = False      # upper 25% unaligned
    s.components.primary_spars[1].align = True       # lower 25% aligned
    s.components.primary_spars[0].width_mm = 6.0
    s.components.primary_spars[0].height_mm = 4.0
    layout = rg.build_rib_layout(geom, s)
    assert len(layout.spars) == 8
    sp = layout.spars

    def yu(x): return float(np.interp(x, geom.x, geom.y_upper)) * chord
    def yl(x): return float(np.interp(x, geom.x, geom.y_lower)) * chord

    # upper/lower at 25 %
    up25, lo25 = sp[0], sp[1]
    assert up25.center_mm == pytest.approx((50.0, yu(0.25)))
    assert lo25.center_mm == pytest.approx((50.0, yl(0.25)))
    assert up25.angle_deg == pytest.approx(0.0)
    # Unaligned 6 x 4 rectangle is axis-aligned.
    poly = up25.polygon
    assert poly is not None and poly.shape == (5, 2)
    assert np.ptp(poly[:, 0]) == pytest.approx(6.0, abs=1e-9)
    assert np.ptp(poly[:, 1]) == pytest.approx(4.0, abs=1e-9)
    # Aligned lower 25 % rectangle is rotated by the local surface tangent angle.
    slope = float(np.interp(0.25, geom.x, np.gradient(geom.y_lower, geom.x)))
    assert lo25.angle_deg == pytest.approx(math.degrees(math.atan(slope)))
    edge = lo25.polygon[1] - lo25.polygon[0]
    assert math.degrees(math.atan2(edge[1], edge[0])) == pytest.approx(lo25.angle_deg, abs=1e-6)

    # 45 % (slots 3,4), max thickness (5,6), highest upper (7), lowest lower (8)
    assert sp[2].center_mm[0] == pytest.approx(90.0)
    assert sp[3].center_mm[0] == pytest.approx(90.0)
    x_mt = geom.max_thickness_x_pct / 100.0
    assert sp[4].center_mm[0] == pytest.approx(x_mt * chord)
    assert sp[4].center_mm[1] == pytest.approx(yu(x_mt))
    assert sp[5].center_mm[0] == pytest.approx(x_mt * chord)
    assert sp[5].center_mm[1] == pytest.approx(yl(x_mt))
    x_hi = float(geom.x[int(np.argmax(geom.y_upper))])
    x_lo = float(geom.x[int(np.argmin(geom.y_lower))])
    assert sp[6].center_mm == pytest.approx((x_hi * chord, yu(x_hi)))
    assert sp[7].center_mm == pytest.approx((x_lo * chord, yl(x_lo)))
    assert all(sg.shape == "Square" and sg.polygon is not None for sg in sp)


def test_extra_spars_y_position_shapes_and_limits():
    geom = base_geom()
    chord = 200.0
    s = rg.default_rib_settings()
    e0 = s.components.extra_spars[0]      # X=10 %, Y=100 % (upper)
    e0.draw = True
    e0.align = False
    e0.width_mm, e0.height_mm = 9.0, 5.0
    e3 = s.components.extra_spars[3]      # X=17.5 %, Y=0 % (lower)
    e3.draw = True
    e3.shape = "Circular"
    e3.width_mm, e3.height_mm = 8.0, 6.0
    e5 = s.components.extra_spars[5]      # X=25 %, Y=50 %
    e5.draw = True
    e5.y_pct = 25.0
    e5.shape = "Circular"
    e5.width_mm, e5.height_mm = 4.0, 4.0
    layout = rg.build_rib_layout(geom, s)
    assert len(layout.spars) == 3
    sq, circ_low, circ_q = layout.spars

    xu = e0.x_pct / 100.0
    yu = float(np.interp(xu, geom.x, geom.y_upper))
    assert sq.center_mm == pytest.approx((xu * chord, yu * chord))
    assert np.ptp(sq.polygon[:, 0]) == pytest.approx(9.0, abs=1e-9)
    assert np.ptp(sq.polygon[:, 1]) == pytest.approx(5.0, abs=1e-9)

    xl = e3.x_pct / 100.0
    ylower = float(np.interp(xl, geom.x, geom.y_lower))
    assert circ_low.shape == "Circular" and circ_low.polygon is None
    assert circ_low.center_mm == pytest.approx((xl * chord, ylower * chord))
    assert circ_low.radius_mm == pytest.approx(3.0)       # min(W,H)/2

    xq = e5.x_pct / 100.0
    yuq = float(np.interp(xq, geom.x, geom.y_upper))
    ylq = float(np.interp(xq, geom.x, geom.y_lower))
    assert circ_q.center_mm == pytest.approx((xq * chord, (ylq + 0.25 * (yuq - ylq)) * chord))
    assert circ_q.radius_mm == pytest.approx(2.0)

    # At most 20 extra spars are resolved even if more are supplied.
    s2 = rg.default_rib_settings()
    for e in s2.components.extra_spars:
        e.draw = True
    s2.components.extra_spars.extend([rg.Spar(True, 50.0, 50.0, 5, 5, "Square", False) for _ in range(5)])
    assert len(rg.build_rib_layout(geom, s2).spars) == 20


# --------------------------------------------------------------------------- #
# Lightening holes
# --------------------------------------------------------------------------- #
def test_lightening_hole_diameter_and_center_from_local_thickness():
    geom = base_geom()
    chord = 200.0
    s = rg.default_rib_settings()
    # customise one hole's diameter / Y to verify formulas
    s.lightening_holes[1].diameter_pct = 40.0
    s.lightening_holes[1].y_pct = 30.0
    for h in s.lightening_holes:
        h.draw = True
    layout = rg.build_rib_layout(geom, s)
    assert len(layout.holes) == 7
    for i, hg in enumerate(layout.holes):
        hole = s.lightening_holes[i]
        xn = hole.x_pct / 100.0
        yu = float(np.interp(xn, geom.x, geom.y_upper)) * chord
        yl = float(np.interp(xn, geom.x, geom.y_lower)) * chord
        local_t = yu - yl
        assert hg.center_mm[0] == pytest.approx(xn * chord)
        assert hg.center_mm[1] == pytest.approx(yl + hole.y_pct / 100.0 * local_t)
        assert hg.radius_mm == pytest.approx(0.5 * hole.diameter_pct / 100.0 * local_t)
        assert 2.0 * hg.radius_mm < local_t       # fits inside the local thickness at 50 % or dialled value
    # Extremely small diameter is skipped.
    s2 = rg.default_rib_settings()
    s2.lightening_holes[0].draw = True
    s2.lightening_holes[0].diameter_pct = 0.0
    assert rg.build_rib_layout(geom, s2).holes == []


# --------------------------------------------------------------------------- #
# Building tabs + incidence
# --------------------------------------------------------------------------- #
def test_building_tabs_two_supported_tabs_baseline_and_widths():
    geom = base_geom()
    chord = 200.0
    s = rg.default_rib_settings()
    t = s.building_tabs
    t.draw = True
    t.building_type = "Supported by two tabs"
    t.wl_pct, t.dl_pct, t.wt_pct, t.dt_pct, t.h_mm = 10.0, 5.0, 10.0, 5.0, 10.0
    layout = rg.build_rib_layout(geom, s)
    assert len(layout.tab_polygons) == 2
    assert layout.tab_baseline is not None
    assert layout.tab_baseline[0][1] == pytest.approx(-10.0)
    assert layout.tab_baseline[1][1] == pytest.approx(-10.0)
    le_tab, te_tab = layout.tab_polygons
    # Leading tab interval [dl, dl + wl] = [10, 30] mm, bottom on baseline.
    assert le_tab[:, 0].min() == pytest.approx(10.0, abs=1e-6)
    assert le_tab[:, 0].max() == pytest.approx(30.0, abs=1e-6)
    assert le_tab[:, 1].min() == pytest.approx(-10.0, abs=1e-9)
    # Trailing tab interval [chord - dt - wt, chord - dt] = [170, 190] mm.
    assert te_tab[:, 0].min() == pytest.approx(170.0, abs=1e-6)
    assert te_tab[:, 0].max() == pytest.approx(190.0, abs=1e-6)
    assert te_tab[:, 1].min() == pytest.approx(-10.0, abs=1e-9)
    assert np.allclose(le_tab[0], le_tab[-1]) and np.allclose(te_tab[0], te_tab[-1])

    # Full bottom jig: one polygon along the complete lower surface down to the baseline.
    t.building_type = "Full bottom jig"
    layout2 = rg.build_rib_layout(geom, s)
    assert len(layout2.tab_polygons) == 1
    jig = layout2.tab_polygons[0]
    assert jig[:, 1].min() == pytest.approx(-10.0, abs=1e-9)
    xs = layout2.outer_lower[:, 0]
    assert jig[:, 0].min() == pytest.approx(float(xs.min()), abs=1e-6)
    assert jig[:, 0].max() == pytest.approx(float(xs.max()), abs=1e-6)

    # Tabs off -> no tabs and incidence ignored.
    t.draw = False
    t.incidence_deg = 5.0
    layout3 = rg.build_rib_layout(geom, s)
    assert layout3.tab_polygons == [] and layout3.tab_baseline is None
    assert layout3.incidence_deg == 0.0
    assert layout3.outer_upper[-1, 1] == pytest.approx(0.0, abs=1e-9)


def test_angle_of_incidence_rotates_airfoil_relative_to_board_baseline():
    geom = base_geom()
    chord = 200.0
    s = rg.default_rib_settings()
    s.building_tabs.draw = True
    s.building_tabs.incidence_deg = 5.0
    layout = rg.build_rib_layout(geom, s)
    assert layout.incidence_deg == pytest.approx(5.0)
    a = math.radians(5.0)
    # The trailing edge point (chord, 0) rotates about the leading edge.
    assert layout.outer_upper[-1, 0] == pytest.approx(chord * math.cos(a), abs=1e-6)
    assert layout.outer_upper[-1, 1] == pytest.approx(chord * math.sin(a), abs=1e-6)
    # Baseline remains horizontal below the leading-edge chord point.
    assert layout.tab_baseline is not None
    assert layout.tab_baseline[0][1] == pytest.approx(-s.building_tabs.h_mm)
    assert layout.tab_baseline[1][1] == pytest.approx(-s.building_tabs.h_mm)
    # Chord line is rotated as well.
    p1 = layout.chord_line[1]
    assert p1[1] == pytest.approx(chord * math.sin(a), abs=1e-6)
    # Tabs still reach the baseline.
    for poly in layout.tab_polygons:
        assert poly[:, 1].min() == pytest.approx(-s.building_tabs.h_mm, abs=1e-9)


# --------------------------------------------------------------------------- #
# Foam-cutting template + station lines
# --------------------------------------------------------------------------- #
def test_template_geometry_height_tilt_and_station_lines():
    geom = base_geom()
    chord = 200.0
    s = rg.default_rib_settings()
    s.template.draw = True
    s.template.w1_mm, s.template.w2_mm, s.template.h_mm = 20.0, 20.0, 30.0
    s.template.alpha_deg = 0.0
    s.template.station_lines = 10
    layout = rg.build_rib_layout(geom, s)
    tpl = layout.template
    assert tpl is not None
    assert tpl.polygon.shape[1] == 2 and np.allclose(tpl.polygon[0], tpl.polygon[-1])
    assert tpl.polygon[:, 0].min() == pytest.approx(-20.0, abs=1e-9)
    assert tpl.polygon[:, 0].max() == pytest.approx(220.0, abs=1e-9)
    assert tpl.top_points[0, 0] == pytest.approx(-20.0)
    assert tpl.top_points[-1, 0] == pytest.approx(220.0)
    # Lower contour is the top boundary between LE and TE.
    lower_mm = geom.y_lower * chord
    assert np.allclose(tpl.top_points[1][1], lower_mm[0])
    # Base height h measured below the lower surface at mid chord; alpha = 0 -> flat bottom.
    mid_lower = float(np.interp(0.5, geom.x, lower_mm))
    y_bottom_at_mid = tpl.bottom_left[1] + (tpl.bottom_right[1] - tpl.bottom_left[1]) * (100.0 - (-20.0)) / 240.0
    assert y_bottom_at_mid == pytest.approx(mid_lower - 30.0, abs=1e-6)
    assert tpl.bottom_left[1] == pytest.approx(tpl.bottom_right[1], abs=1e-9)

    # Station lines: N = 10 -> indices 0..10 at x = 0..200 mm.
    assert len(tpl.station_lines) == 11
    assert [sl.index for sl in tpl.station_lines] == list(range(11))
    assert tpl.station_lines[0].x_mm == pytest.approx(0.0)
    assert tpl.station_lines[-1].x_mm == pytest.approx(200.0)
    sl5 = tpl.station_lines[5]
    assert sl5.x_mm == pytest.approx(100.0)
    assert sl5.upper_mm[1] == pytest.approx(float(np.interp(0.5, geom.x, geom.y_upper)) * chord)
    assert sl5.lower_mm[1] == pytest.approx(mid_lower)
    assert layout.station_lines == list(tpl.station_lines)

    # Station marks are trimmed short ticks at the surfaces (not full chord lines).
    up_tick, lo_tick = rg.station_tick_segments(sl5)
    assert up_tick[0] == pytest.approx(sl5.upper_mm)
    assert up_tick[1][1] - up_tick[0][1] == pytest.approx(rg.STATION_TICK_MM)
    assert up_tick[1][0] == pytest.approx(sl5.x_mm)
    assert lo_tick[0] == pytest.approx(sl5.lower_mm)
    assert lo_tick[0][1] - lo_tick[1][1] == pytest.approx(rg.STATION_TICK_MM)
    assert lo_tick[1][0] == pytest.approx(sl5.x_mm)

    # Drawing trim: the outer airfoil outline is trimmed where it meets the template
    # (upper contour only; the template top already provides the lower contour).
    assert layout.outer_trimmed is not None
    assert np.allclose(layout.outer_trimmed, layout.outer_upper[::-1], atol=1e-9)
    assert layout.outer_trimmed[-1] == pytest.approx((0.0, 0.0), abs=1e-9)
    assert layout.outer_trimmed[-1] == pytest.approx(tpl.top_points[1], abs=1e-9)   # meets template at LE
    assert layout.outer_trimmed[0] == pytest.approx(tpl.top_points[-2], abs=1e-9)   # meets template at TE
    # When the template is disabled the outer contour is not trimmed.
    s.template.draw = False
    layout_no_tpl = rg.build_rib_layout(geom, s)
    assert layout_no_tpl.outer_trimmed is None

    # Positive alpha tilts the base line down toward the right (angle = alpha).
    s.template.draw = True
    s.template.alpha_deg = 10.0
    tpl2 = rg.build_rib_layout(geom, s).template
    assert tpl2 is not None
    dx = tpl2.bottom_right[0] - tpl2.bottom_left[0]
    dy = tpl2.bottom_right[1] - tpl2.bottom_left[1]
    assert dy < 0.0
    assert math.degrees(math.atan2(dy, dx)) == pytest.approx(-10.0, abs=1e-6)

    # Template disabled -> none.
    s.template.draw = False
    assert rg.build_rib_layout(geom, s).template is None
    assert rg.build_rib_layout(geom, s).station_lines == []


# --------------------------------------------------------------------------- #
# JSON presets
# --------------------------------------------------------------------------- #
def test_json_preset_roundtrip_and_defaults(tmp_path):
    s = comprehensive_settings()
    s.chord_mm = 321.5
    s.components.extra_spars[7].shape = "Circular"
    s.components.primary_spars[0].width_mm = 6.25
    s.lightening_holes[2].diameter_pct = 42.0
    s.building_tabs.building_type = "Full bottom jig"
    s.building_tabs.incidence_deg = -1.5
    s.template.alpha_deg = 3.25
    s.template.station_lines = 14

    path = tmp_path / "preset.json"
    rg.save_rib_preset(path, s)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["chord_mm"] == pytest.approx(321.5)
    assert len(raw["components"]["extra_spars"]) == 20
    assert len(raw["lightening_holes"]) == 7
    loaded = rg.load_rib_preset(path)
    assert loaded == s
    assert rg.rib_settings_from_dict(rg.rib_settings_to_dict(s)) == s

    # Missing keys fall back to defaults; bad values are coerced/clamped.
    partial = rg.rib_settings_from_dict({"chord_mm": -5, "draw_skin": "no", "components": {"le_shape": "Bogus"}})
    d = rg.default_rib_settings()
    assert partial.chord_mm == pytest.approx(0.1)
    assert partial.draw_skin is False
    assert partial.components.le_shape == d.components.le_shape
    assert len(partial.components.primary_spars) == 8 and len(partial.components.extra_spars) == 20
    assert len(partial.lightening_holes) == 7
    empty = rg.rib_settings_from_dict({})
    assert empty == d
    with pytest.raises(ValueError):
        bad = tmp_path / "bad.json"
        bad.write_text("[1, 2, 3]", encoding="utf-8")
        rg.load_rib_preset(bad)


# --------------------------------------------------------------------------- #
# DXF export
# --------------------------------------------------------------------------- #
def test_export_dxf_r2000_layers_entities_and_mm_scale(tmp_path):
    geom = base_geom()
    s = comprehensive_settings()
    layout = rg.build_rib_layout(geom, s)
    path = tmp_path / "rib_R2000.dxf"
    returned = rg.export_rib_dxf(path, layout, version="R2000")
    assert returned == path and path.exists()
    doc = ezdxf.readfile(str(path))
    assert doc.dxfversion == "AC1015"
    assert int(doc.header["$INSUNITS"]) == 4
    for layer in rg.LAYER_NAMES:
        assert layer in doc.layers

    msp = doc.modelspace()
    by_layer: dict[str, list] = {name: [] for name in rg.LAYER_NAMES}
    for e in msp:
        by_layer[e.dxf.layer].append(e)

    # AIRFOIL_OUTER and RIB_SKIN_CUT: one closed LWPOLYLINE each.
    for layer in ("AIRFOIL_OUTER", "RIB_SKIN_CUT"):
        assert len(by_layer[layer]) == 1
        e = by_layer[layer][0]
        assert e.dxftype() == "LWPOLYLINE" and e.closed is True
    # LE + TE stock polygons.
    assert [e.dxftype() for e in by_layer["LE_TE_STOCK"]] == ["LWPOLYLINE", "LWPOLYLINE"]
    assert all(e.closed for e in by_layer["LE_TE_STOCK"])
    # SPARS: 4 primary squares + 1 square extra + 1 circular extra.
    spar_types = [e.dxftype() for e in by_layer["SPARS"]]
    assert spar_types.count("LWPOLYLINE") == 5
    assert spar_types.count("CIRCLE") == 1
    assert all(e.closed for e in by_layer["SPARS"] if e.dxftype() == "LWPOLYLINE")
    # LIGHTENING_HOLES: 7 circles.
    assert [e.dxftype() for e in by_layer["LIGHTENING_HOLES"]] == ["CIRCLE"] * 7
    # BUILDING_TABS: 2 polygons + baseline line.
    assert [e.dxftype() for e in by_layer["BUILDING_TABS"]].count("LWPOLYLINE") == 2
    assert [e.dxftype() for e in by_layer["BUILDING_TABS"]].count("LINE") == 1
    # FOAM_TEMPLATE: 1 template polygon + 2 short tick lines per station (0..10).
    foam_types = [e.dxftype() for e in by_layer["FOAM_TEMPLATE"]]
    assert foam_types.count("LWPOLYLINE") == 1
    assert foam_types.count("LINE") == 22
    # Each station tick is short (length = STATION_TICK_MM) — lines are trimmed at the surfaces.
    tick_lines = [e for e in by_layer["FOAM_TEMPLATE"] if e.dxftype() == "LINE"]
    lengths = [math.dist((e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)) for e in tick_lines]
    assert all(L == pytest.approx(rg.STATION_TICK_MM) for L in lengths)
    # CHORD_AND_TEXT: chord line + text labels (name/info + station numbers).
    text_types = [e.dxftype() for e in by_layer["CHORD_AND_TEXT"]]
    assert "LINE" in text_types and "TEXT" in text_types
    all_text = " ".join(e.dxf.text for e in by_layer["CHORD_AND_TEXT"] if e.dxftype() == "TEXT")
    assert "NACA 2412" in all_text

    # True mm scale: the outer contour spans 200 mm chord.
    outer = by_layer["AIRFOIL_OUTER"][0]
    pts = np.array([(p[0], p[1]) for p in outer.get_points("xy")])
    assert pts[:, 0].min() == pytest.approx(0.0, abs=1e-6)
    assert pts[:, 0].max() == pytest.approx(200.0, abs=1e-6)
    # Circles live in mm space too.
    hole_radii = sorted(e.dxf.radius for e in by_layer["LIGHTENING_HOLES"])
    assert max(hole_radii) > 5.0 and max(hole_radii) < 20.0


def test_export_dxf_r12_and_version_validation(tmp_path):
    geom = base_geom()
    layout = rg.build_rib_layout(geom, comprehensive_settings())
    path = tmp_path / "rib_R12.dxf"
    rg.export_rib_dxf(path, layout, version="R12")
    doc = ezdxf.readfile(str(path))
    assert doc.dxfversion == "AC1009"
    for layer in rg.LAYER_NAMES:
        assert layer in doc.layers
    msp = doc.modelspace()
    # R12 has no LWPOLYLINE: closed 2-D POLYLINE entities are used instead.
    outer = [e for e in msp if e.dxf.layer == "AIRFOIL_OUTER"]
    assert len(outer) == 1 and outer[0].dxftype() == "POLYLINE"
    assert outer[0].is_closed is True
    assert any(e.dxftype() == "CIRCLE" for e in msp if e.dxf.layer == "LIGHTENING_HOLES")
    assert any(e.dxftype() == "TEXT" for e in msp if e.dxf.layer == "CHORD_AND_TEXT")

    with pytest.raises(ValueError):
        rg.export_rib_dxf(tmp_path / "x.dxf", layout, version="R2018X")


# --------------------------------------------------------------------------- #
# 1:1 PDF tiling + export
# --------------------------------------------------------------------------- #
def test_compute_page_tiles_counts_and_coverage():
    # 200 mm chord rib fits one A4 page width? content width = 190 mm -> 2 columns, 1 row.
    tiles = rg.compute_page_tiles((0.0, -20.0, 200.0, 40.0), page="A4", margin_mm=10.0)
    assert len(tiles) == 2 and tiles[0].cols == 2 and tiles[0].rows == 1
    assert tiles[0].page_w_mm == pytest.approx(210.0) and tiles[0].page_h_mm == pytest.approx(297.0)
    assert tiles[0].x0 == pytest.approx(0.0) and tiles[1].x0 == pytest.approx(190.0)
    assert tiles[1].x1 >= 200.0
    assert tiles[0].y0 == pytest.approx(-20.0)
    assert [t.index for t in tiles] == [1, 2]
    assert len({(t.col, t.row) for t in tiles}) == 2

    # Letter: content 195.9 mm wide -> 2 columns for 200 mm.
    letter = rg.compute_page_tiles((0.0, 0.0, 200.0, 40.0), page="Letter", margin_mm=10.0)
    assert len(letter) == 2 and letter[0].cols == 2
    assert letter[0].page_w_mm == pytest.approx(215.9)

    # Large drawing: 600 x 400 mm on A4 -> 4 columns x 2 rows = 8 pages, ordered top row first.
    big = rg.compute_page_tiles((0.0, 0.0, 600.0, 400.0), page="A4", margin_mm=10.0)
    assert len(big) == 8 and big[0].cols == 4 and big[0].rows == 2
    assert big[0].row == 1 and big[4].row == 0
    assert max(t.x1 for t in big) >= 600.0
    assert max(t.y1 for t in big) >= 400.0

    # Small drawing fits a single page.
    one = rg.compute_page_tiles((0.0, 0.0, 50.0, 20.0), page="A4")
    assert len(one) == 1 and one[0].cols == 1 and one[0].rows == 1

    with pytest.raises(ValueError):
        rg.compute_page_tiles((0.0, 0.0, 10.0, 10.0), page="A3")
    with pytest.raises(ValueError):
        rg.compute_page_tiles((0.0, 0.0, 10.0, 10.0), margin_mm=105.0)


def test_export_rib_pdf_multipage_and_page_count(tmp_path):
    geom = base_geom()
    s = comprehensive_settings()
    layout = rg.build_rib_layout(geom, s)
    # Put the rib on a huge chord so tiling creates several pages.
    s2 = copy.deepcopy(s)
    s2.chord_mm = 600.0
    layout2 = rg.build_rib_layout(geom, s2)
    path = tmp_path / "rib_1to1.pdf"
    # Force Portrait here to verify the explicit override and the A4 portrait page box;
    # the automatic orientation for this very wide drawing (fewer landscape tiles) is
    # covered by test_export_rib_pdf_auto_landscape_for_wide_rib.
    p, tiles = rg.export_rib_pdf(path, layout2, page="A4", margin_mm=10.0, orientation="portrait")
    assert p == path and path.exists()
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 2000
    assert len(tiles) > 1
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(path))
        assert len(reader.pages) == len(tiles)
        # A4 page is exactly 210 x 297 mm -> points at 72 dpi (true 1:1 page size).
        box = reader.pages[0].mediabox
        assert float(box.width) == pytest.approx(210.0 / 25.4 * 72.0, abs=0.5)
        assert float(box.height) == pytest.approx(297.0 / 25.4 * 72.0, abs=0.5)
    except ImportError:  # pragma: no cover
        pass
    # Single page export still works.
    path1 = tmp_path / "rib_one_page.pdf"
    _, tiles1 = rg.export_rib_pdf(path1, layout, page="Letter")
    assert path1.exists() and len(tiles1) >= 1
    with pytest.raises(ValueError):
        rg.export_rib_pdf(tmp_path / "bad.pdf", layout, page="A3")


def test_export_rib_pdf_auto_landscape_for_wide_rib(tmp_path):
    # Wide rib: 250 mm chord x 40 mm thick (NACA 0016, default drawing settings).
    # Printable area on A4 with 10 mm margins: Portrait 190 x 277 mm (2 pages),
    # Landscape 277 x 190 mm (1 page) -> automatic Landscape, one single page.
    geom = generate_naca4(0.0, 4.0, 16.0)
    s = rg.default_rib_settings("NACA 0016")
    s.chord_mm = 250.0
    layout = rg.build_rib_layout(geom, s)
    minx, miny, maxx, maxy = layout.bbox
    rib_w, rib_h = maxx - minx, maxy - miny
    assert rib_w == pytest.approx(250.0, abs=0.1)
    assert rib_h == pytest.approx(40.0, abs=1.5)       # 16 % of 250 mm chord
    assert rib_w <= 277.0 and rib_h <= 190.0            # fits A4 landscape printable area
    assert rib_w > 190.0                                # does NOT fit portrait width

    # Pure orientation/tiling helper agrees with the PDF behaviour.
    assert rg.choose_page_orientation(layout.bbox, page="A4", margin_mm=10.0) == "landscape"
    portrait_tiles = rg.compute_page_tiles(layout.bbox, page="A4", margin_mm=10.0, orientation="portrait")
    assert len(portrait_tiles) == 2
    auto_tiles = rg.compute_page_tiles(layout.bbox, page="A4", margin_mm=10.0, orientation="auto")
    assert len(auto_tiles) == 1
    assert auto_tiles[0].page_w_mm == pytest.approx(297.0)
    assert auto_tiles[0].page_h_mm == pytest.approx(210.0)
    assert auto_tiles[0].cols == 1 and auto_tiles[0].rows == 1

    path = tmp_path / "wide_rib.pdf"
    p, tiles = rg.export_rib_pdf(path, layout, page="A4", margin_mm=10.0)
    assert p == path and path.exists()
    assert len(tiles) == 1
    assert tiles[0].page_w_mm == pytest.approx(297.0, abs=0.25)
    assert tiles[0].page_h_mm == pytest.approx(210.0, abs=0.25)
    assert tiles[0].cols == 1 and tiles[0].rows == 1
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 2000
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(path))
        assert len(reader.pages) == 1
        box = reader.pages[0].mediabox
        # A4 Landscape = 297 x 210 mm in PDF points (72 dpi): ~842 x 595 pt.
        assert float(box.width) == pytest.approx(842.0, abs=1.0)
        assert float(box.height) == pytest.approx(595.0, abs=1.0)
    except ImportError:  # pragma: no cover
        pass

    # Explicit override still forces Portrait: the same wide rib tiles on 2 pages.
    portrait_path = tmp_path / "wide_rib_portrait.pdf"
    _, ptiles = rg.export_rib_pdf(
        portrait_path, layout, page="A4", margin_mm=10.0, orientation="portrait"
    )
    assert len(ptiles) == 2
    assert ptiles[0].page_w_mm == pytest.approx(210.0, abs=0.25)
    assert ptiles[0].page_h_mm == pytest.approx(297.0, abs=0.25)
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(portrait_path))
        assert len(reader.pages) == 2
        box = reader.pages[0].mediabox
        assert float(box.width) == pytest.approx(210.0 / 25.4 * 72.0, abs=1.0)
        assert float(box.height) == pytest.approx(297.0 / 25.4 * 72.0, abs=1.0)
    except ImportError:  # pragma: no cover
        pass

    # Tabs/foam template extend the measured bbox: the comprehensive drawing at
    # 250 mm chord is 290 mm wide, so Landscape needs 2 tiles just like Portrait
    # -> the tie keeps Portrait (and the extra geometry IS accounted for).
    s_wide = comprehensive_settings()
    s_wide.chord_mm = 250.0
    layout_wide = rg.build_rib_layout(geom, s_wide)
    assert (layout_wide.bbox[2] - layout_wide.bbox[0]) == pytest.approx(290.0, abs=0.1)
    assert rg.choose_page_orientation(layout_wide.bbox, page="A4", margin_mm=10.0) == "portrait"

    # A smaller comprehensive drawing with tabs/template (200 mm chord -> 240 mm
    # bbox) still prefers Landscape: 1 page vs 2 Portrait pages.
    s_small = comprehensive_settings()
    s_small.chord_mm = 200.0
    layout_small = rg.build_rib_layout(geom, s_small)
    assert (layout_small.bbox[2] - layout_small.bbox[0]) == pytest.approx(240.0, abs=0.1)
    assert rg.choose_page_orientation(layout_small.bbox, page="A4", margin_mm=10.0) == "landscape"

    # Fewer landscape tiles also wins for a large multi-page drawing.
    s_big = comprehensive_settings()
    s_big.chord_mm = 600.0
    layout_big = rg.build_rib_layout(base_geom(), s_big)
    assert rg.choose_page_orientation(layout_big.bbox, page="A4", margin_mm=10.0) == "landscape"
    _, ltiles = rg.export_rib_pdf(tmp_path / "big_auto.pdf", layout_big, page="A4", margin_mm=10.0)
    assert len(ltiles) == 3                       # Landscape 3 pages vs 4 Portrait pages
    assert ltiles[0].page_w_mm == pytest.approx(297.0, abs=0.25)

    # Explicit overrides and invalid values.
    assert rg.choose_page_orientation(layout.bbox, page="A4", orientation="landscape") == "landscape"
    assert rg.choose_page_orientation(layout.bbox, page="A4", orientation="portrait") == "portrait"
    with pytest.raises(ValueError):
        rg.choose_page_orientation(layout.bbox, page="A4", orientation="sideways")
    with pytest.raises(ValueError):
        rg.compute_page_tiles(layout.bbox, page="A4", orientation="sideways")


def test_print_pdf_file_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        rg.print_pdf_file(tmp_path / "missing.pdf")
