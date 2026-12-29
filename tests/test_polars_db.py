"""Phase 3C SQLite polar CRUD + cascade + legacy-protection tests."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from src import db
from src.geometry import generate_naca4
from src.polars import PolarPoint


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.executescript(db.SCHEMA_SQL)
    db.ensure_polar_schema(c)
    yield c
    c.close()


def _airfoil(conn, name="Test Airfoil"):
    geom = generate_naca4(2, 4, 12)
    return db.create_airfoil(conn, name, "note", geom)


def test_polar_schema_indexes_and_empty_tables(conn):
    idx = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='polars'").fetchall()]
    for expected in ("idx_polars_airfoil", "idx_polars_reynolds", "idx_polars_source", "idx_polars_airfoil_re"):
        assert expected in idx
    assert db.count_polars(conn) == 0
    assert db.list_polars(conn) == []


def test_save_load_list_and_delete_polars(conn):
    aid = _airfoil(conn)
    pts = [PolarPoint(2.0, 0.22, 0.012, 0.006, -0.05, 1.0, 0.9), PolarPoint(-1.0, -0.08, 0.02, 0.01, -0.02, 1.0, 0.6)]
    legacy_id = db.save_polar(
        conn, aid, "Legacy Re 100k", pts, source="legacy", polar_type=1, reynolds=100000.0,
        mach=0.0, ncrit=9.0, is_custom=False, polar_id=500,
    )
    assert legacy_id == 500
    custom_id = db.save_polar(
        conn, aid, "XFoil run", pts, source="xfoil", polar_type=2, reynolds=150000.0,
        mach=0.05, ncrit=12.0, note="computed with XFoil", is_custom=True,
    )
    assert custom_id != 500
    imported_id = db.save_polar(
        conn, aid, "Imported", [PolarPoint(0.0, 0.25, 0.015)], source="imported",
        reynolds=50000.0, is_custom=True,
    )
    assert db.count_polars(conn) == 3
    assert db.count_polars(conn, custom_only=True) == 2
    assert db.airfoil_ids_with_polars(conn) == {aid}
    assert db.polar_reynolds_values(conn, aid) == [50000.0, 100000.0, 150000.0]

    loaded = db.load_polar(conn, legacy_id)
    assert loaded is not None
    assert loaded.name == "Legacy Re 100k" and loaded.source == "legacy"
    assert loaded.is_custom is False and loaded.airfoil_name == "Test Airfoil"
    assert [p.alpha for p in loaded.points] == [-1.0, 2.0]       # sorted by alpha on save
    assert loaded.points[1].cl == pytest.approx(0.22)
    assert loaded.points[1].cdp == pytest.approx(0.006)
    assert loaded.points[1].cm == pytest.approx(-0.05)
    assert loaded.points[1].top_xtr == pytest.approx(1.0)
    loaded2 = db.load_polar(conn, custom_id)
    assert loaded2 is not None and loaded2.polar_type == 2 and loaded2.ncrit == pytest.approx(12.0)
    assert loaded2.note == "computed with XFoil"
    assert loaded2.created_utc

    summaries = db.list_polars(conn, aid)
    assert [s.id for s in summaries] == [imported_id, legacy_id, custom_id]  # ordered by Re then type/id
    assert db.get_polar_summary(conn, custom_id).source == "xfoil"
    custom_list = db.list_polars(conn, custom_only=True)
    assert {s.id for s in custom_list} == {custom_id, imported_id}
    assert [s.id for s in db.list_polars(conn, search="XFoil")] == [custom_id]

    # Legacy polars are protected; custom/imported can be deleted.
    with pytest.raises(ValueError):
        db.delete_polar(conn, legacy_id)
    db.delete_polar(conn, custom_id)
    db.delete_polar(conn, imported_id)
    assert db.count_polars(conn) == 1
    assert db.load_polar(conn, custom_id) is None
    assert conn.execute("SELECT COUNT(*) FROM polar_points WHERE polar_id = ?", (custom_id,)).fetchone()[0] == 0
    with pytest.raises(KeyError):
        db.delete_polar(conn, 999999)


def test_find_polar_at_re_prefers_custom_and_tolerates_small_differences(conn):
    aid = _airfoil(conn, "Type2 Airfoil")
    pts = [PolarPoint(0.0, 0.2, 0.015), PolarPoint(2.0, 0.4, 0.018)]
    legacy_id = db.save_polar(conn, aid, "Legacy 100k", pts, source="legacy", reynolds=100000.0, is_custom=False, polar_id=700)
    assert db.find_polar_at_re(conn, aid, 100000.0).id == legacy_id
    assert db.find_polar_at_re(conn, aid, 100000.4).id == legacy_id     # tolerance
    assert db.find_polar_at_re(conn, aid, 120000.0) is None
    custom_id = db.save_polar(conn, aid, "Custom 100k", pts, source="xfoil", reynolds=100000.0, is_custom=True)
    # A custom/XFoil polar at the same Re wins over the legacy one.
    assert db.find_polar_at_re(conn, aid, 100000.0).id == custom_id


def test_save_polar_validation_and_cascade(conn):
    aid = _airfoil(conn)
    with pytest.raises(ValueError):
        db.save_polar(conn, aid, "Empty", [], reynolds=100000.0)
    with pytest.raises(ValueError):
        db.save_polar(conn, aid, "Bad Re", [PolarPoint(0.0, 0.1, 0.02)], reynolds=0.0)
    with pytest.raises(ValueError):
        db.save_polar(conn, aid, "   ", [PolarPoint(0.0, 0.1, 0.02)], reynolds=1000.0)
    pid = db.save_polar(
        conn, aid, "Cascade test",
        [(0.0, 0.1, 0.02), (-5.0, float("nan"), 0.02)],   # NaN point is skipped
        reynolds=100000.0,
    )
    loaded = db.load_polar(conn, pid)
    assert len(loaded.points) == 1
    # Deleting the airfoil cascades to polars and polar_points.
    db.delete_airfoil(conn, aid)
    assert conn.execute("SELECT COUNT(*) FROM polars").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM polar_points").fetchone()[0] == 0
