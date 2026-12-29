"""Tests for the pure-NumPy replacements in utils/math_utils.py."""

from __future__ import annotations

import numpy as np
import pytest

from utils.math_utils import (
    PchipInterpolator,
    label_connected_components,
    largest_connected_component,
    savgol_filter,
    smoothing_spline,
)


def test_pchip_interpolates_knots_and_preserves_monotone_data():
    x = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
    y = np.array([0.0, 0.4, 0.9, 0.95, 1.0])
    interp = PchipInterpolator(x, y)
    assert np.allclose(interp(x), y, atol=1e-12)
    grid = np.linspace(0.0, 1.0, 101)
    vals = interp(grid)
    # Monotone data stays monotone (no overshoot, unlike a plain cubic spline).
    assert np.all(np.diff(vals) >= -1e-12)
    assert interp(0.35) == pytest.approx(float(PchipInterpolator(x, y)(np.array([0.35]))[0]))
    with pytest.raises(ValueError):
        PchipInterpolator([0.0, 0.0, 1.0], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        PchipInterpolator([0.0, 1.0], [0.0])


def test_savgol_filter_preserves_polynomials_and_smooths_noise():
    x = np.linspace(-1.0, 1.0, 81)
    cubic = 1.5 * x**3 - 2.0 * x + 0.7
    assert np.allclose(savgol_filter(cubic, 11, 3), cubic, atol=1e-10)
    rng = np.random.default_rng(42)
    clean = np.sin(3.0 * x)
    noisy = clean + 0.05 * rng.normal(size=x.size)
    filtered = savgol_filter(noisy, 11, 3)
    assert np.mean((filtered - clean) ** 2) < 0.25 * np.mean((noisy - clean) ** 2)
    with pytest.raises(ValueError):
        savgol_filter(noisy, 10, 3)
    with pytest.raises(ValueError):
        savgol_filter(noisy, 5, 5)


def test_smoothing_spline_reduces_roughness_and_pins_endpoints():
    t = np.arange(60, dtype=float)
    rng = np.random.default_rng(7)
    y = np.exp(-0.5 * ((t - 30.0) / 10.0) ** 2) + 0.01 * rng.normal(size=t.size)
    assert np.array_equal(smoothing_spline(y, 0.0), y)
    z = smoothing_spline(y, 1e-4)
    assert z[0] == y[0] and z[-1] == y[-1]
    rough = lambda a: float(np.sqrt(np.mean(np.diff(a, n=2) ** 2)))
    assert rough(z) < rough(y)
    assert np.sum((z - y) ** 2) < 5e-4
    with pytest.raises(ValueError):
        smoothing_spline(y, -1.0)


def test_connected_components_8_connectivity_and_largest_component():
    mask = np.zeros((20, 30), dtype=bool)
    mask[2:8, 2:8] = True          # square component (36 px)
    mask[10:12, 15:20] = True      # small 10 px component
    mask[12, 19] = True            # diagonal neighbour joins the second component (11 px)
    mask[0, 29] = True             # single isolated pixel
    labels, count = label_connected_components(mask)
    assert count == 3
    sizes = sorted(np.bincount(labels.ravel())[1:].tolist())
    assert sizes == [1, 11, 36]
    largest = largest_connected_component(mask)
    assert np.array_equal(largest, np.pad(np.ones((6, 6), dtype=bool), ((2, 12), (2, 22))))
    with pytest.raises(ValueError):
        largest_connected_component(np.zeros((5, 5), dtype=bool))
    with pytest.raises(ValueError):
        label_connected_components(np.zeros(5, dtype=bool))
