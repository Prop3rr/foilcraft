"""Phase 3C pure polar tests: .pol parsing/export, aero calcs, XFoil runner, settings."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src import polars as pl
from src.geometry import generate_naca4
from src.resources import xfoil_exe_path


SAMPLE_POL = """
   
       XFOIL         Version 6.94
  
 Calculated polar for: NACA 2412                                       
  
 1 1 Reynolds number fixed          Mach number fixed         
  
 xtrf =   1.000 (top)        1.000 (bottom)  
 Mach =   0.000     Re =     0.100 e 6     Ncrit =   9.000
  
  alpha     CL        CD       CDp       CM    Top_Xtr Bot_Xtr
 ------- -------- --------- --------- -------- ------- -------
  -4.000  -0.3988   0.01995   0.01080  -0.0233  1.0000  0.2048
  -2.000  -0.1614   0.01705   0.01028  -0.0299  0.9764  0.6638
   0.000   0.2478   0.01693   0.01002  -0.0642  0.9017  1.0000
   2.000   0.6000   0.01800   0.01010  -0.0600  0.8500  1.0000
   4.000   0.7025   0.01632   0.00861  -0.0577  0.6528  1.0000
"""


def synth_polar() -> pl.Polar:
    return pl.Polar(
        name="Synth", source="legacy", polar_type=1, reynolds=100000.0, mach=0.0, ncrit=9.0,
        points=[
            pl.PolarPoint(-2.0, -0.2, 0.020, 0.010, -0.05, 1.0, 0.5),
            pl.PolarPoint(0.0, 0.0, 0.010, 0.005, -0.02, 1.0, 0.6),
            pl.PolarPoint(2.0, 0.2, 0.012, 0.006, 0.01, 1.0, 0.7),
            pl.PolarPoint(4.0, 0.4, 0.020, 0.010, 0.04, 1.0, 0.8),
        ],
    )


# --------------------------------------------------------------------------- #
# .pol parsing / writing
# --------------------------------------------------------------------------- #
def test_parse_xfoil_pol_text_header_and_points():
    polars = pl.parse_pol_text(SAMPLE_POL)
    assert len(polars) == 1
    polar = polars[0]
    assert polar.name == "NACA 2412"
    assert polar.reynolds == pytest.approx(100000.0)     # Fortran "0.100 e 6"
    assert polar.mach == pytest.approx(0.0)
    assert polar.ncrit == pytest.approx(9.0)
    assert polar.polar_type == 1
    assert polar.source == "imported" and polar.is_custom is True
    assert len(polar.points) == 5
    p0 = polar.points[0]
    assert p0.alpha == pytest.approx(-4.0) and p0.cl == pytest.approx(-0.3988)
    assert p0.cd == pytest.approx(0.01995) and p0.cdp == pytest.approx(0.01080)
    assert p0.cm == pytest.approx(-0.0233)
    assert p0.top_xtr == pytest.approx(1.0) and p0.bot_xtr == pytest.approx(0.2048)
    assert polar.alpha_min == pytest.approx(-4.0) and polar.alpha_max == pytest.approx(4.0)


def test_parse_multiple_blocks_short_rows_and_errors():
    text = (
        "Calculated polar for: A\n Reynolds number fixed = 50000.0\n Mach = 0.1\n Ncrit = 9.0\n"
        " alpha CL CD\n -2.0 -0.1 0.02\n 0.0 0.2 0.01\n"
        "Calculated polar for: B\n Reynolds number fixed = 100000.0\n"
        " alpha CL CD CDp Cm\n 0.0 0.3 0.012 0.006 -0.05\n 5.0 0.9 0.03 0.02 -0.04\n"
    )
    polars = pl.parse_pol_text(text)
    assert [p.name for p in polars] == ["A", "B"]
    assert polars[0].reynolds == pytest.approx(50000.0) and polars[0].mach == pytest.approx(0.1)
    assert len(polars[0].points) == 2
    assert polars[0].points[0].cdp is None and polars[0].points[0].cm is None
    assert polars[1].points[1].cm == pytest.approx(-0.04)
    assert polars[1].points[1].top_xtr is None

    with pytest.raises(ValueError):
        pl.parse_pol_text("just a header, no data\n")
    one = pl.parse_pol_text("  alpha CL CD\n 0.0 0.1 0.02\n", default_name="No header")
    assert one[0].name == "No header" and len(one[0].points) == 1


def test_format_pol_roundtrip_preserves_values():
    polar = synth_polar()
    text = pl.format_pol(polar)
    assert "Calculated polar for: Synth" in text
    assert "Polar type = 1" in text
    back = pl.parse_pol_text(text)
    assert len(back) == 1
    b = back[0]
    assert b.reynolds == pytest.approx(100000.0)
    assert b.ncrit == pytest.approx(9.0)
    assert b.polar_type == 1
    assert len(b.points) == 4
    for orig, got in zip(polar.points, b.points):
        assert got.alpha == pytest.approx(orig.alpha, abs=1e-3)
        assert got.cl == pytest.approx(orig.cl, abs=1e-4)
        assert got.cd == pytest.approx(orig.cd, abs=1e-5)
        assert got.cdp == pytest.approx(orig.cdp, abs=1e-5)
        assert got.cm == pytest.approx(orig.cm, abs=1e-4)
        assert got.top_xtr == pytest.approx(orig.top_xtr, abs=1e-4)
        assert got.bot_xtr == pytest.approx(orig.bot_xtr, abs=1e-4)


def test_export_multi_pol_and_csv(tmp_path):
    a = synth_polar()
    b = pl.Polar(name="Second", source="xfoil", polar_type=2, reynolds=50000.0, points=[pl.PolarPoint(0.0, 0.1, 0.02)])
    pol_path = tmp_path / "out.pol"
    pl.export_polars_pol(pol_path, [a, b])
    parsed = pl.parse_pol_file(pol_path)
    assert [p.name for p in parsed] == ["Synth", "Second"]
    assert len(parsed[0].points) == 4 and len(parsed[1].points) == 1
    assert parsed[0].points[0].cdp == pytest.approx(0.010)
    assert parsed[1].reynolds == pytest.approx(50000.0) and parsed[1].polar_type == 2

    csv_path = tmp_path / "out.csv"
    pl.export_polars_csv(csv_path, [a, b])
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 + 4 + 1
    assert lines[0].startswith("airfoil_id,polar_id,polar_name,")
    assert "Synth" in lines[1] and lines[1].split(",")[9] == "-2.000"
    with pytest.raises(ValueError):
        pl.export_polars_pol(tmp_path / "empty.pol", [])
    with pytest.raises(ValueError):
        pl.export_polars_csv(tmp_path / "empty.csv", [])
    with pytest.raises(FileNotFoundError):
        pl.parse_pol_file(tmp_path / "missing.pol")


# --------------------------------------------------------------------------- #
# Aerodynamic calculations
# --------------------------------------------------------------------------- #
def test_polar_metrics_interpolation_and_glide_ratio():
    polar = synth_polar()
    assert pl.interpolate_cl(polar, 1.0) == pytest.approx(0.1)
    assert pl.interpolate_cl(polar, -2.0) == pytest.approx(-0.2)
    assert pl.interpolate_cl(polar, 10.0) is None
    m = pl.polar_metrics(polar)
    assert m["max_cl"] == pytest.approx(0.4) and m["alpha_at_max_cl"] == pytest.approx(4.0)
    assert m["min_cd"] == pytest.approx(0.010) and m["alpha_at_min_cd"] == pytest.approx(0.0)
    assert m["max_ld"] == pytest.approx(20.0) and m["alpha_at_max_ld"] == pytest.approx(4.0)
    assert m["zero_lift_alpha"] == pytest.approx(0.0)
    assert m["cl_at_alpha0"] == pytest.approx(0.0)
    ratios = pl.glide_ratio_points(polar)
    assert ratios[1] == pytest.approx((0.0, 0.0))
    assert ratios[2] == pytest.approx((2.0, 0.2 / 0.012))
    # Zero-lift crossing between two non-zero points.
    pol2 = pl.Polar(name="x", points=[pl.PolarPoint(0.0, -0.2, 0.02), pl.PolarPoint(4.0, 0.2, 0.02)])
    assert pl.polar_metrics(pol2)["zero_lift_alpha"] == pytest.approx(2.0)
    assert pl.polar_metrics(pol2)["cl_at_alpha0"] == pytest.approx(-0.2)
    assert pl.polar_label(polar) == "Synth · Re 100,000 · Type 1"
    empty = pl.Polar(name="empty")
    assert pl.polar_metrics(empty)["max_cl"] is None


def test_interpolate_point_all_columns_exact_and_outside():
    polar = synth_polar()
    exact = pl.interpolate_point(polar, 2.0)
    assert exact is not None and exact.cl == pytest.approx(0.2) and exact.cd == pytest.approx(0.012)
    mid = pl.interpolate_point(polar, 1.0)
    assert mid is not None
    assert mid.cl == pytest.approx(0.1)
    assert mid.cd == pytest.approx(0.011)
    assert mid.cdp == pytest.approx(0.0055)
    assert mid.cm == pytest.approx(-0.005)
    assert mid.top_xtr == pytest.approx(1.0) and mid.bot_xtr == pytest.approx(0.65)
    assert pl.interpolate_point(polar, 99.0) is None
    assert pl.interpolate_point(pl.Polar(name="empty"), 0.0) is None


def test_parse_cp_text_splits_upper_lower():
    text = "# x Cp\n1.0 0.10\n0.5 -0.60\n0.0 -1.20\n0.5 0.40\n1.0 0.08\n"
    dist = pl.parse_cp_text(text)
    assert len(dist.contour) == 5
    assert len(dist.upper) == 3 and len(dist.lower) == 3
    assert [p[0] for p in dist.upper] == [0.0, 0.5, 1.0]
    assert dist.upper[-1] == pytest.approx((1.0, 0.10))
    assert dist.lower[-1] == pytest.approx((1.0, 0.08))
    with pytest.raises(ValueError):
        pl.parse_cp_text("# empty\n")


# --------------------------------------------------------------------------- #
# XFoil settings JSON
# --------------------------------------------------------------------------- #
def test_xfoil_settings_defaults_roundtrip_and_clamp(tmp_path):
    d = pl.default_xfoil_settings()
    assert d.processing_type == 1 and d.iterations == 10 and d.alpha_step == pytest.approx(0.10)
    assert d.max_alpha_range == pytest.approx(36.0) and d.ncrit == pytest.approx(9.0)
    assert d.ppar_enabled and d.ppar_n == 80 and d.timeout_s == pytest.approx(60.0)
    path = tmp_path / "xfoil_settings.json"
    s = pl.XfoilSettings(iterations=150, ncrit=12.0, mach=0.1, timeout_s=25.0, confirm_on_timeout=False)
    pl.save_xfoil_settings(path, s)
    loaded = pl.load_xfoil_settings(path)
    assert loaded == s
    assert pl.xfoil_settings_from_dict(pl.xfoil_settings_to_dict(s)) == s
    clamped = pl.xfoil_settings_from_dict({"iterations": -5, "processing_type": 99, "mach": "bad", "ncrit": 100})
    assert clamped.iterations == 1 and clamped.processing_type == 3
    assert clamped.mach == pytest.approx(0.0) and clamped.ncrit == pytest.approx(30.0)
    assert pl.load_xfoil_settings(tmp_path / "missing.json") == d


# --------------------------------------------------------------------------- #
# XFoil runner script + timeout wrapper
# --------------------------------------------------------------------------- #
def test_runner_scripts_and_validation():
    script = pl.build_xfoil_polar_script(
        "airfoil.dat", reynolds=100000, mach=0.0, ncrit=12.0,
        alpha_start=-8, alpha_end=13, alpha_step=0.5, iterations=100, polar_filename="polar.pol",
    )
    for token in ("LOAD", "airfoil.dat", "PANE", "OPER", "VISC 100000", "VPAR", "12", "ITER",
                  "PACC", "polar.pol", "ASEQ -8 13 0.5", "QUIT"):
        assert token in script
    cp_script = pl.build_xfoil_cp_script("airfoil.dat", alpha_deg=4.0, reynolds=100000, alpha_step=0.5) if False else pl.build_xfoil_cp_script("airfoil.dat", alpha_deg=4.0, reynolds=100000)
    for token in ("ALFA 4", "CPWR", "cp.txt", "QUIT"):
        assert token in cp_script

    with pytest.raises(ValueError):
        pl.build_xfoil_polar_script("a.dat", reynolds=1000, alpha_start=0, alpha_end=10, alpha_step=0)
    with pytest.raises(ValueError):
        pl.build_xfoil_polar_script("a.dat", reynolds=1000, alpha_start=10, alpha_end=0, alpha_step=1)
    with pytest.raises(ValueError):
        pl.build_xfoil_polar_script("a.dat", reynolds=1000, alpha_start=-50, alpha_end=50, alpha_step=0.1)
    with pytest.raises(ValueError):
        pl.build_xfoil_polar_script("a.dat", reynolds=10, alpha_start=0, alpha_end=5, alpha_step=1)
    with pytest.raises(ValueError):
        pl.build_xfoil_polar_script("a.dat", reynolds=1000, mach=1.5, alpha_start=0, alpha_end=5, alpha_step=1)
    with pytest.raises(ValueError):
        pl.build_xfoil_cp_script("a.dat", alpha_deg=float("nan"), reynolds=1000)


def test_run_command_with_timeout_success_and_timeout(tmp_path):
    ok = pl.run_command_with_timeout(
        [sys.executable, "-c", "import sys; print('hello ' + sys.stdin.read().strip())"],
        input_text="world\n", cwd=tmp_path, timeout=20, hide_window=True,
    )
    assert ok.returncode == 0 and ok.stdout.strip() == "hello world"
    with pytest.raises(subprocess.TimeoutExpired):
        pl.run_command_with_timeout(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            input_text="", cwd=tmp_path, timeout=0.25, hide_window=True,
        )


def test_run_xfoil_polar_validation_errors(tmp_path):
    geom = generate_naca4(2, 4, 12)
    with pytest.raises(FileNotFoundError):
        pl.run_xfoil_polar(tmp_path / "missing_xfoil.exe", geom, reynolds=100000)
    exe = xfoil_exe_path() or tmp_path / "missing_xfoil.exe"
    with pytest.raises(ValueError):
        pl.run_xfoil_polar(exe, geom, reynolds=100000, polar_type=9)
    with pytest.raises(ValueError):
        pl.run_xfoil_polar(exe, geom, reynolds=100000, alpha_step=-1)
    with pytest.raises(FileNotFoundError):
        pl.run_xfoil_cp(tmp_path / "missing_xfoil.exe", geom, alpha_deg=2.0, reynolds=100000)


@pytest.mark.skipif(xfoil_exe_path() is None, reason="Legacy Xfoil.exe not available")
def test_run_xfoil_polar_real_executable_end_to_end():
    geom = generate_naca4(2, 4, 12)
    res = pl.run_xfoil_polar(
        xfoil_exe_path(), geom, reynolds=100000, mach=0.0, ncrit=9.0,
        alpha_start=-2.0, alpha_end=4.0, alpha_step=1.0, polar_type=2,
        iterations=100, timeout_s=60.0, airfoil_name="NACA 2412",
    )
    polar = res.polar
    assert polar.source == "xfoil" and polar.is_custom is True
    assert polar.polar_type == 2
    assert polar.reynolds == pytest.approx(100000.0)
    assert "NACA 2412" in polar.name and "Type 2" in polar.name
    assert res.elapsed_s > 0.0 and res.returncode == 0
    assert len(polar.points) >= 5
    alphas = [p.alpha for p in polar.points]
    assert min(alphas) >= -2.0 - 1e-6 and max(alphas) <= 4.0 + 1e-6
    # Lift curve should pass near CL ~0.25 at alpha=0 for NACA 2412.
    cl0 = pl.interpolate_cl(polar, 0.0)
    assert cl0 is not None and 0.1 <= cl0 <= 0.4
    metrics = pl.polar_metrics(polar)
    assert metrics["max_ld"] is not None and metrics["max_ld"] > 15.0
    # Points carry CDp / CM / transition columns from the XFoil .pol file.
    assert any(p.cdp is not None and p.cdp > 0 for p in polar.points)
    assert any(p.cm is not None for p in polar.points)


@pytest.mark.skipif(xfoil_exe_path() is None, reason="Legacy Xfoil.exe not available")
def test_run_xfoil_cp_real_executable_end_to_end():
    geom = generate_naca4(2, 4, 12)
    res = pl.run_xfoil_cp(
        xfoil_exe_path(), geom, alpha_deg=4.0, reynolds=100000.0,
        mach=0.0, ncrit=9.0, iterations=100, timeout_s=60.0, airfoil_name="NACA 2412",
    )
    dist = res.distribution
    assert len(dist.contour) > 50
    assert len(dist.upper) > 10 and len(dist.lower) > 10
    # Minimum Cp on the upper surface should be clearly negative at alpha=4.
    assert min(cp for _, cp in dist.upper) < -1.0
    assert res.cl is not None and 0.5 < res.cl < 0.9
