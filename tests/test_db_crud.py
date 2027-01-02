"""Tests for the SQLite CRUD helpers used by Management / Import / Process."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from src import db
from src.geometry import modify_airfoil, normalize_airfoil


def naca4(m: float, p: float, t: float, n: int = 120):
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    yc = np.zeros_like(x) if (m == 0 or p == 0) else np.where(
        x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2)
    )
    return list(zip(x * 100.0, (yc + yt) * 100.0)), list(zip(x * 100.0, (yc - yt) * 100.0))


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.executescript(db.SCHEMA_SQL)
    yield c
    c.close()


def make_geom(m=0.02, p=0.4, t=0.12):
    upper, lower = naca4(m, p, t)
    return normalize_airfoil(upper, lower)


def test_create_read_update_duplicate_delete_custom_airfoil(conn):
    g = make_geom()
    new_id = db.create_airfoil(conn, "My Airfoil", "  imported   note  ", g)
    summary = db.get_airfoil(conn, new_id)
    assert summary is not None
    assert summary.name == "My Airfoil"
    assert summary.note == "imported note"
    assert summary.is_custom is True
    assert summary.n_points == 201
    assert summary.max_thickness_pct == pytest.approx(g.max_thickness_pct, abs=1e-5)
    coords = db.load_coordinates(conn, new_id)
    assert coords.shape == (201, 2)
    assert np.allclose(coords, g.selig)

    # Duplicate name is rejected case-insensitively.
    with pytest.raises(sqlite3.IntegrityError):
        db.create_airfoil(conn, "MY AIRFOIL", None, g)

    # Rename + note edit.
    db.update_airfoil(conn, new_id, name="Renamed", note="A new\n note", note_is_set=True)
    summary = db.get_airfoil(conn, new_id)
    assert summary.name == "Renamed"
    assert summary.note == "A new note"
    db.update_airfoil(conn, new_id, note="", note_is_set=True)
    assert db.get_airfoil(conn, new_id).note is None

    # Duplicate copies coordinates and becomes custom.
    dup_id = db.duplicate_airfoil(conn, new_id)
    dup = db.get_airfoil(conn, dup_id)
    assert dup_id != new_id
    assert dup.name == "Renamed (copy)"
    assert dup.is_custom is True
    assert np.allclose(db.load_coordinates(conn, dup_id), g.selig)

    # Delete custom works and removes coordinates.
    db.delete_airfoil(conn, dup_id)
    assert db.get_airfoil(conn, dup_id) is None
    assert db.load_coordinates(conn, dup_id).shape == (0,)

    # load_all_coordinates returns everything still present.
    all_coords = db.load_all_coordinates(conn)
    assert set(all_coords) == {new_id}
    assert db.count_custom_airfoils(conn) == 1


def test_any_airfoil_can_be_deleted_from_sqlite_copy(conn):
    g = make_geom()
    base_id = db.create_airfoil(conn, "Base section", None, g, library_code=0, library_name="Base library")
    summary = db.get_airfoil(conn, base_id)
    assert summary.is_custom is False
    db.delete_airfoil(conn, base_id)
    assert db.get_airfoil(conn, base_id) is None
    assert db.load_coordinates(conn, base_id).shape == (0,)
    with pytest.raises(KeyError):
        db.delete_airfoil(conn, base_id)


def test_modified_geometry_can_be_saved_as_new_airfoil(conn):
    g = make_geom()
    modified = modify_airfoil(g, thickness_scale_pct=110.0, camber_scale_pct=50.0, te_gap_pct=0.5)
    new_id = db.create_airfoil(conn, "NACA 2412 (modified)", "Modified from NACA 2412", modified)
    s = db.get_airfoil(conn, new_id)
    assert s.max_thickness_pct == pytest.approx(modified.max_thickness_pct, abs=1e-4)
    assert s.max_camber_pct == pytest.approx(modified.max_camber_pct, abs=1e-4)
    assert s.te_gap_pct == pytest.approx(0.5, abs=1e-5)
    # Sanity vs the source: +10% thickness locally (plus the small TE wedge ramp).
    assert s.max_thickness_pct == pytest.approx(g.max_thickness_pct * 1.1, abs=0.3)
    assert s.max_camber_pct == pytest.approx(g.max_camber_pct * 0.5, rel=1e-3)


def test_unique_name_and_search(conn):
    g = make_geom()
    db.create_airfoil(conn, "Alpha", "first note", g)
    assert db.unique_name(conn, "Beta") == "Beta"
    assert db.unique_name(conn, "Alpha") == "Alpha (copy)"
    db.create_airfoil(conn, "Alpha (copy)", None, g)
    assert db.unique_name(conn, "Alpha") == "Alpha (copy 2)"
    found = db.search_airfoils(conn, "first note")
    assert [a.name for a in found] == ["Alpha"]
    assert len(db.search_airfoils(conn, "alpha")) == 2


def test_delete_airfoil_cascades_to_polars_and_points(conn):
    conn.executescript(db.POLAR_SCHEMA_SQL)
    g = make_geom()
    aid = db.create_airfoil(conn, "Polar host", None, g)
    pid = db.save_polar(
        conn,
        aid,
        "Polar host Re 200k",
        [(0.0, 0.2, 0.01), (1.0, 0.4, 0.012)],
        reynolds=200_000.0,
    )
    assert db.count_polars(conn) == 1
    db.delete_airfoil(conn, aid)
    assert db.get_airfoil(conn, aid) is None
    assert conn.execute("SELECT COUNT(*) FROM polars WHERE id = ?", (pid,)).fetchone()[0] == 0
    assert (
        conn.execute("SELECT COUNT(*) FROM polar_points WHERE polar_id = ?", (pid,)).fetchone()[0]
        == 0
    )


def test_bulk_delete_and_airfoils_without_polars(conn):
    conn.executescript(db.POLAR_SCHEMA_SQL)
    g = make_geom()
    ids = [db.create_airfoil(conn, f"Section {i}", None, g) for i in range(4)]
    db.save_polar(conn, ids[0], "Section 0 polar", [(0.0, 0.2, 0.01)], reynolds=100_000.0)
    db.save_polar(conn, ids[2], "Section 2 polar", [(0.0, 0.2, 0.01)], reynolds=100_000.0)

    without = db.list_airfoils_without_polars(conn)
    assert {a.id for a in without} == {ids[1], ids[3]}

    removed = db.delete_airfoils(conn, [ids[0], ids[1], 999_999])
    assert removed == 2
    assert db.get_airfoil(conn, ids[0]) is None
    assert db.get_airfoil(conn, ids[1]) is None
    assert db.count_polars(conn) == 1
    assert {a.id for a in db.list_airfoils_without_polars(conn)} == {ids[3]}
    assert db.delete_airfoils(conn, []) == 0
