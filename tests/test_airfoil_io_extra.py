"""Phase 3A I/O tests: .PRO/.COR/.KOO/.TXT formats and import-adjust toggle."""

from __future__ import annotations

import numpy as np
import pytest

from src import airfoil_io as io
from src.geometry import generate_naca4, normalize_airfoil


def _geom():
    return generate_naca4(2.0, 4.0, 12.0)


def test_pro_export_and_parse_roundtrip(tmp_path):
    geom = _geom()
    text = io.format_pro("NACA 2412", geom.selig, note="unit test note")
    lines = text.splitlines()
    assert lines[0].startswith("; Foilcraft")
    assert "NAME=NACA 2412" in lines
    assert f"POINTS={geom.selig.shape[0]}" in text

    path = tmp_path / "section.PRO"
    io.export_pro(path, "NACA 2412", geom.selig, note="unit test note")
    parsed = io.read_airfoil_file(path)
    assert parsed.name == "NACA 2412"
    assert parsed.format == "pro"
    assert len(parsed.upper_points) == 101 and len(parsed.lower_points) == 101
    reg = normalize_airfoil(parsed.upper_points, parsed.lower_points)
    assert reg.max_thickness_pct == pytest.approx(12.0, abs=0.05)
    assert reg.max_camber_pct == pytest.approx(2.0, abs=0.05)


def test_parse_pro_text_plain_name_and_lednicer_coordinates():
    geom = _geom()
    led = io.format_lednicer("X", geom.selig).splitlines()
    # Replace the first line with a plain (non key=value) name, keep two blocks.
    text = "PRO Lednicer section\n; comment\n" + "\n".join(led[1:])
    parsed = io.parse_pro_text(text)
    assert parsed.name == "PRO Lednicer section"
    assert parsed.format == "pro"
    assert parsed.upper_points[0][0] == pytest.approx(1.0)
    assert parsed.upper_points[-1][0] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        io.parse_pro_text("NAME=Nope\n; no coordinates\n")


def test_cor_lednicer_roundtrip_and_layout(tmp_path):
    geom = _geom()
    path = tmp_path / "section.cor"
    io.export_lednicer_cor(path, "COR Section", geom.selig)
    text = path.read_text(encoding="utf-8")
    blocks = [b for b in text.split("\n\n") if b.strip()]
    assert len(blocks) == 2
    first = blocks[0].strip().splitlines()
    second = blocks[1].strip().splitlines()
    assert first[0] == "COR Section"
    # Headerless second block starts at the leading edge (x≈0) and ends at TE (x≈1).
    first_xy = [tuple(map(float, ln.split())) for ln in first[1:]]
    second_xy = [tuple(map(float, ln.split())) for ln in second]
    assert first_xy[0][0] > first_xy[-1][0]      # upper block TE -> LE
    assert second_xy[0][0] < second_xy[-1][0]    # lower block LE -> TE
    assert second_xy[0][0] == pytest.approx(0.0, abs=1e-9)
    assert second_xy[-1][0] == pytest.approx(1.0, abs=1e-9)

    parsed = io.read_airfoil_file(path)
    assert parsed.name == "COR Section"
    assert parsed.format == "lednicer"
    reg = normalize_airfoil(parsed.upper_points, parsed.lower_points)
    assert reg.max_thickness_pct == pytest.approx(12.0, abs=0.05)
    assert reg.max_camber_pct == pytest.approx(2.0, abs=0.05)


def test_koo_and_txt_export_roundtrip(tmp_path):
    geom = _geom()
    for ext, exporter in (("koo", io.export_koo), ("txt", io.export_txt), ("dat", io.export_selig_dat)):
        path = tmp_path / f"section.{ext}"
        exporter(path, "NACA 2412", geom.selig)
        parsed = io.read_airfoil_file(path)
        assert parsed.name == "NACA 2412"
        assert parsed.format == "selig"
        reg = normalize_airfoil(parsed.upper_points, parsed.lower_points)
        assert reg.max_thickness_pct == pytest.approx(12.0, abs=0.05)
        assert reg.max_camber_pct == pytest.approx(2.0, abs=0.05)


def test_import_adjustment_toggle_on_tilted_dat_file(tmp_path):
    geom = _geom()
    angle = np.radians(12.0)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    tilted = geom.selig @ rot.T * 3.0 + np.array([1.0, 0.5])
    path = tmp_path / "tilted.dat"
    io.export_selig_dat(path, "Tilted 2412", tilted)

    _, adjusted = io.import_airfoil_file(path, adjust=True)
    _, raw = io.import_airfoil_file(path, adjust=False)
    adj_te = 0.5 * (adjusted.y_upper[-1] + adjusted.y_lower[-1])
    raw_te = 0.5 * (raw.y_upper[-1] + raw.y_lower[-1])
    assert adj_te == pytest.approx(0.0, abs=1e-9)
    assert abs(raw_te) > 0.05
    assert adjusted.max_thickness_pct == pytest.approx(12.0, abs=0.2)
    assert raw.max_thickness_pct != pytest.approx(adjusted.max_thickness_pct, abs=0.2)


def test_export_validation_errors(tmp_path):
    with pytest.raises(ValueError):
        io.format_pro("X", np.zeros((3, 3)))
    with pytest.raises(ValueError):
        io.format_lednicer("X", np.zeros((4, 2)))
    with pytest.raises(ValueError):
        io.format_txt_table("X", np.zeros((2, 2)))
    with pytest.raises(FileNotFoundError):
        io.read_airfoil_file(tmp_path / "missing.dat")
