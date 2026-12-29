"""Phase 3A raster import tests (threshold + silhouette tracing)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.geometry import generate_naca4
from src.raster_import import (
    import_raster_file,
    otsu_threshold,
    trace_airfoil_from_image,
)


def _synthetic_mask(m=2.0, p=4.0, t=12.0, width=640, height=320, chord_px=500.0, fill=True) -> np.ndarray:
    geom = generate_naca4(m, p, t)
    pts = np.vstack([geom.selig])
    px = np.column_stack(
        [70.0 + pts[:, 0] * chord_px, height / 2.0 - pts[:, 1] * chord_px]
    ).astype(np.int32)
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)
    polygon = [tuple(map(int, p)) for p in px]
    if fill:
        draw.polygon(polygon, fill=0)
    else:
        draw.line(polygon + [polygon[0]], fill=0, width=2)
    return np.array(img, dtype=np.uint8)


def test_otsu_threshold_separates_bimodal_image():
    img = np.zeros((20, 20), np.uint8)
    img[10:, :] = 200
    thr = otsu_threshold(img)
    assert 1 <= thr < 200


def test_trace_filled_silhouette_recovers_geometry():
    img = _synthetic_mask(m=2.0, p=4.0, t=12.0)
    res = trace_airfoil_from_image(img, name="synthetic")
    assert res.format == "raster"
    assert res.name == "synthetic"
    assert res.image_size == (640, 320)
    assert res.foreground_columns > 400
    geom = res.geom
    assert geom.selig.shape == (201, 2)
    assert geom.max_thickness_pct == pytest.approx(12.0, abs=0.35)
    assert geom.max_camber_pct == pytest.approx(2.0, abs=0.35)
    assert geom.te_gap_pct == pytest.approx(0.0, abs=0.4)
    assert geom.selig[0, 0] == pytest.approx(1.0)


def test_trace_outline_line_art_and_ignore_stray_marks():
    img = _synthetic_mask(m=0.0, p=4.0, t=12.0, fill=False)
    # Add a stray small black blob in the corner; largest component must win.
    img[5:15, 5:20] = 0
    res = trace_airfoil_from_image(img)
    assert res.geom.max_thickness_pct == pytest.approx(12.0, abs=0.6)
    assert res.geom.max_camber_pct == pytest.approx(0.0, abs=0.3)


def test_trace_white_on_black_with_invert():
    img = 255 - _synthetic_mask(m=2.0, p=4.0, t=12.0)
    res = trace_airfoil_from_image(img, invert=True)
    assert res.geom.max_thickness_pct == pytest.approx(12.0, abs=0.35)
    assert res.geom.max_camber_pct == pytest.approx(2.0, abs=0.35)


def test_trace_rgb_pil_image_and_noise_robustness():
    gray = _synthetic_mask(m=0.0, p=4.0, t=10.0)
    rgb = np.dstack([gray, gray, gray])
    res = trace_airfoil_from_image(Image.fromarray(rgb))
    assert res.geom.max_thickness_pct == pytest.approx(10.0, abs=0.35)


def test_import_raster_file_png_bmp_gif_tif(tmp_path):
    img = _synthetic_mask(m=2.0, p=4.0, t=12.0)
    for ext in ("png", "bmp", "tif"):
        path = tmp_path / f"airfoil.{ext}"
        Image.fromarray(img).save(path)
        res = import_raster_file(path)
        assert res.name == "airfoil"
        assert res.geom.max_thickness_pct == pytest.approx(12.0, abs=0.35)
    gif_path = tmp_path / "airfoil.gif"
    Image.fromarray(img).convert("1").save(gif_path)
    res = import_raster_file(gif_path)
    assert res.geom.max_thickness_pct == pytest.approx(12.0, abs=0.6)


def test_raster_errors(tmp_path):
    with pytest.raises(ValueError):
        trace_airfoil_from_image(np.full((50, 50), 255, np.uint8))
    with pytest.raises(ValueError):
        trace_airfoil_from_image(np.full((50, 50), 255, np.uint8) - 0)  # empty mask
    bad = tmp_path / "not_an_image.bmp"
    bad.write_text("garbage", encoding="utf-8")
    with pytest.raises(ValueError):
        import_raster_file(bad)
    with pytest.raises(FileNotFoundError):
        import_raster_file(tmp_path / "missing.png")
