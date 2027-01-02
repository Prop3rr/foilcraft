"""Unit tests for the geometric similarity matcher (src.geometry)."""

from __future__ import annotations

import numpy as np
import pytest

from src.geometry import (
    AirfoilSignature,
    airfoil_similarity,
    make_signature,
    normalize_airfoil,
    rank_similar_airfoils,
    signature_from_normalized,
    signature_from_selig,
    similarity_percentage,
)


def naca4(m: float, p: float, t: float, n: int = 120):
    """Closed-TE NACA 4-digit airfoil in percent chord, LE -> TE per surface."""
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
    return list(zip(x * 100.0, (yc + yt) * 100.0)), list(zip(x * 100.0, (yc - yt) * 100.0))


def sig(m: float, p: float, t: float) -> AirfoilSignature:
    upper, lower = naca4(m, p, t)
    return signature_from_normalized(normalize_airfoil(upper, lower))


def test_identical_airfoils_have_zero_distance():
    a = sig(0.02, 0.4, 0.12)
    res = airfoil_similarity(a, a)
    assert res.rmse == pytest.approx(0.0, abs=1e-12)
    assert res.thickness_diff_pct == pytest.approx(0.0, abs=1e-12)
    assert res.camber_diff_pct == pytest.approx(0.0, abs=1e-12)
    assert res.score == pytest.approx(0.0, abs=1e-12)
    assert similarity_percentage(res) == pytest.approx(100.0, abs=1e-9)


def test_similarity_percentage_is_bounded_and_monotonic():
    base = sig(0.02, 0.4, 0.12)
    near = airfoil_similarity(base, sig(0.021, 0.4, 0.121))
    far = airfoil_similarity(base, sig(0.06, 0.4, 0.20))
    near_pct = similarity_percentage(near)
    far_pct = similarity_percentage(far)
    assert 0.0 <= far_pct < near_pct < 100.0


def test_rmse_and_score_formula_are_exact_for_simple_signatures():
    grid = np.linspace(0.0, 1.0, 5)
    zeros = np.zeros_like(grid)
    a = make_signature(grid, zeros + 0.05, zeros - 0.05)   # t = 10%, camber = 0
    b = make_signature(grid, zeros + 0.07, zeros - 0.05)   # t = 12%, camber = 1%
    res = airfoil_similarity(a, b, thickness_weight=0.5, camber_weight=0.25)

    # du = -0.02, dl = 0 -> rmse = sqrt(0.5 * (0.02^2 + 0)) = 0.014142...
    assert res.rmse == pytest.approx(np.sqrt(0.5 * 0.02**2), rel=1e-12)
    assert res.thickness_diff_pct == pytest.approx(2.0, abs=1e-9)
    assert res.camber_diff_pct == pytest.approx(1.0, abs=1e-9)
    expected_score = res.rmse + 0.5 * 2.0 / 100.0 + 0.25 * 1.0 / 100.0
    assert res.score == pytest.approx(expected_score, rel=1e-12)

    # Symmetric when the grids match.
    res_ab = airfoil_similarity(a, b)
    res_ba = airfoil_similarity(b, a)
    assert res_ab.rmse == pytest.approx(res_ba.rmse, abs=1e-12)
    assert res_ab.score == pytest.approx(res_ba.score, abs=1e-12)


def test_signature_from_selig_matches_normalized_signature():
    upper, lower = naca4(0.02, 0.4, 0.12)
    geom = normalize_airfoil(upper, lower)
    from_norm = signature_from_normalized(geom)
    from_selig = signature_from_selig(
        geom.selig,
        max_thickness_pct=geom.max_thickness_pct,
        max_camber_pct=geom.max_camber_pct,
    )
    assert np.allclose(from_norm.grid, from_selig.grid)
    assert np.allclose(from_norm.upper, from_selig.upper)
    assert np.allclose(from_norm.lower, from_selig.lower)
    res = airfoil_similarity(from_norm, from_selig)
    assert res.score == pytest.approx(0.0, abs=1e-12)


def test_thickness_change_is_detected_and_penalised():
    base = sig(0.02, 0.4, 0.12)
    thicker = sig(0.02, 0.4, 0.15)
    res = airfoil_similarity(base, thicker)
    assert res.thickness_diff_pct == pytest.approx(3.0, abs=0.05)
    assert res.camber_diff_pct == pytest.approx(0.0, abs=0.05)
    assert res.rmse > 0.0
    assert res.score > res.rmse


def test_rank_similar_orders_closest_first_and_respects_limits():
    target = sig(0.02, 0.4, 0.12)                  # NACA 2412
    near = sig(0.021, 0.4, 0.121)                  # slightly different
    mid = sig(0.03, 0.4, 0.13)                     # moderately different
    far = sig(0.06, 0.4, 0.20)                     # very different
    candidates = {10: far, 20: near, 30: target, 40: mid}

    ranked = rank_similar_airfoils(target, candidates)
    ids = [key for key, _ in ranked]
    assert ids[0] == 30                            # identical copy first
    assert ids[1] == 20                            # near second
    assert ids.index(40) < ids.index(10)           # mid before far
    scores = [res.score for _, res in ranked]
    assert scores == sorted(scores)

    excluded = rank_similar_airfoils(target, candidates, exclude_ids=(30,))
    assert 30 not in [key for key, _ in excluded]
    top2 = rank_similar_airfoils(target, candidates, top_n=2)
    assert len(top2) == 2
    assert [key for key, _ in top2] == ids[:2]


def test_rank_similar_accepts_iterable_and_interpolates_different_grids():
    target = sig(0.02, 0.4, 0.12)
    # Coarser grid for the candidate (different number of points).
    thetas = np.linspace(0.0, np.pi, 41)
    x = 0.5 * (1.0 - np.cos(thetas))
    yt = 5.0 * 0.12 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    m, p = 0.02, 0.4
    yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
    coarse = make_signature(x, yc + yt, yc - yt)

    ranked = rank_similar_airfoils(target, [(1, coarse)])
    assert len(ranked) == 1
    res = ranked[0][1]
    assert res.rmse < 0.01                          # same shape sampled differently
    assert res.rmse > 0.0
    assert res.thickness_diff_pct == pytest.approx(0.0, abs=0.2)
