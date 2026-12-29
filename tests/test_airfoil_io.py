"""Unit tests for .dat/.cor import and .dat/.dxf export (src.airfoil_io)."""

from __future__ import annotations

import numpy as np
import pytest

import ezdxf

from src.airfoil_io import (
    export_dxf_outline,
    export_selig_dat,
    format_selig_dat,
    import_airfoil_file,
    parse_airfoil_text,
    read_airfoil_file,
)
from src.geometry import normalize_airfoil


def naca4(m: float, p: float, t: float, n: int = 80):
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
    return list(zip(x * 100.0, (yc + yt) * 100.0)), list(zip(x * 100.0, (yc - yt) * 100.0))


def geom(m=0.02, p=0.4, t=0.12):
    upper, lower = naca4(m, p, t)
    return normalize_airfoil(upper, lower)


SELIG_TEXT = """NACA 0012 test
1.000000 0.000000
0.500000 0.060000
0.000000 0.000000
0.500000 -0.060000
1.000000 0.000000
"""

LEDNICER_TEXT = """LED test section

1.000000 0.000000
0.500000 0.060000
0.000000 0.000000

0.000000 0.000000
0.500000 -0.060000
1.000000 0.000000
"""


def test_parse_selig_text_detects_single_block():
    parsed = parse_airfoil_text(SELIG_TEXT)
    assert parsed.format == "selig"
    assert parsed.name == "NACA 0012 test"
    assert len(parsed.upper_points) == 3
    assert len(parsed.lower_points) == 3
    # Upper block is TE -> LE, lower block is LE -> TE.
    assert parsed.upper_points[0][0] == pytest.approx(1.0)
    assert parsed.upper_points[-1][0] == pytest.approx(0.0)
    assert parsed.lower_points[0][0] == pytest.approx(0.0)
    assert parsed.lower_points[-1][0] == pytest.approx(1.0)


def test_parse_lednicer_text_detects_two_blocks():
    parsed = parse_airfoil_text(LEDNICER_TEXT)
    assert parsed.format == "lednicer"
    assert parsed.name == "LED test section"
    assert len(parsed.upper_points) == 3
    assert len(parsed.lower_points) == 3
    assert parsed.upper_points[1] == (0.5, 0.06)
    assert parsed.lower_points[1] == (0.5, -0.06)


def test_selig_and_lednicer_of_same_geometry_normalise_identically():
    s = parse_airfoil_text(SELIG_TEXT)
    l = parse_airfoil_text(LEDNICER_TEXT)
    gs = normalize_airfoil(s.upper_points, s.lower_points)
    gl = normalize_airfoil(l.upper_points, l.lower_points)
    assert gs.max_thickness_pct == pytest.approx(gl.max_thickness_pct, abs=1e-9)
    assert gs.max_camber_pct == pytest.approx(gl.max_camber_pct, abs=1e-9)
    assert np.allclose(gs.selig, gl.selig)


def test_parse_handles_comments_commas_name_default_and_crlf():
    lines = SELIG_TEXT.strip().splitlines()
    comma_lines = [lines[0]] + [line.replace(" ", ", ") for line in lines[1:]]
    text = "# comment\r\n; another\r\n" + "\r\n".join(comma_lines) + "\r\n"
    parsed = parse_airfoil_text(text, default_name="fallback")
    assert parsed.format == "selig"
    assert parsed.name == "NACA 0012 test"

    no_header = "\n".join(SELIG_TEXT.splitlines()[1:])
    parsed2 = parse_airfoil_text(no_header, default_name="from_stem")
    assert parsed2.name == "from_stem"


def test_parse_rejects_garbage_and_bad_single_block():
    with pytest.raises(ValueError):
        parse_airfoil_text("just a name\nno coordinates here\n")
    with pytest.raises(ValueError):
        # Single block with the leading edge at the boundary has no Selig turn point.
        parse_airfoil_text("0.0 0.0\n0.5 0.05\n1.0 0.0\n0.5 -0.05\n")


def test_format_and_export_selig_roundtrip(tmp_path):
    g = geom()
    text = format_selig_dat("NACA 2412", g.selig)
    lines = text.strip().splitlines()
    assert lines[0] == "NACA 2412"
    assert len(lines) == 1 + g.selig.shape[0]
    parsed = parse_airfoil_text(text)
    assert parsed.format == "selig"
    reg = normalize_airfoil(parsed.upper_points, parsed.lower_points)
    assert reg.max_thickness_pct == pytest.approx(g.max_thickness_pct, abs=0.02)
    assert reg.max_camber_pct == pytest.approx(g.max_camber_pct, abs=0.02)
    assert np.allclose(reg.selig, g.selig, atol=2e-7)

    out = tmp_path / "nested" / "NACA_2412.dat"
    returned = export_selig_dat(out, "NACA 2412", g.selig)
    assert returned == out
    assert out.exists()
    back = read_airfoil_file(out)
    assert back.name == "NACA 2412"
    assert back.format == "selig"


def test_import_airfoil_file_supports_cor_extension(tmp_path):
    g = geom(0.02, 0.4, 0.12)
    path = tmp_path / "my_section.cor"
    path.write_text(format_selig_dat("My Section", g.selig), encoding="utf-8")
    parsed, imported = import_airfoil_file(path)
    assert parsed.name == "My Section"
    assert imported.selig.shape == g.selig.shape
    assert imported.max_thickness_pct == pytest.approx(g.max_thickness_pct, abs=0.02)
    assert imported.max_camber_pct == pytest.approx(g.max_camber_pct, abs=0.02)
    # Output is standard Selig: TE -> LE -> TE with unit chord.
    assert imported.selig[0, 0] == pytest.approx(1.0)
    assert imported.selig[-1, 0] == pytest.approx(1.0)
    assert imported.selig[100, 0] == pytest.approx(0.0, abs=1e-12)


def test_export_dxf_outline_is_unit_chord_closed_lwpolyline(tmp_path):
    g = geom()
    path = export_dxf_outline(tmp_path / "outline.dxf", g.selig)
    assert path.exists()
    doc = ezdxf.readfile(str(path))
    msp = doc.modelspace()
    polylines = list(msp.query("LWPOLYLINE"))
    assert len(polylines) == 1
    pl = polylines[0]
    assert pl.closed is True
    assert pl.dxf.layer == "AIRFOIL"
    pts = [(p[0], p[1]) for p in pl.get_points("xy")]
    assert len(pts) == g.selig.shape[0]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    assert min(xs) == pytest.approx(0.0, abs=1e-12)
    assert max(xs) == pytest.approx(1.0, abs=1e-12)
    assert min(ys) == pytest.approx(g.y_lower.min(), abs=1e-9)
    assert max(ys) == pytest.approx(g.y_upper.max(), abs=1e-9)


def test_export_rejects_bad_coordinate_arrays(tmp_path):
    with pytest.raises(ValueError):
        format_selig_dat("x", np.zeros((3, 3)))
    with pytest.raises(ValueError):
        export_dxf_outline(tmp_path / "bad.dxf", np.zeros((2, 2)))
