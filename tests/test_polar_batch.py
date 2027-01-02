"""Tests for multi-Reynolds background batch polar generation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src import db
from src.geometry import generate_naca4
from src.polar_batch import BatchPolarWorker
from src.polars import XfoilSettings


def _prepare_db(tmp_path):
    dbfile = tmp_path / "batch.db"
    conn = db.connect(dbfile)
    conn.executescript(db.SCHEMA_SQL)
    conn.executescript(db.POLAR_SCHEMA_SQL)
    geom = generate_naca4(2.0, 4.0, 12.0)
    ids = [
        db.create_airfoil(conn, "Batch A", None, geom),
        db.create_airfoil(conn, "Batch B", None, geom),
    ]
    conn.commit()
    conn.close()
    return dbfile, ids


def test_batch_worker_saves_every_reynolds_number_per_airfoil(tmp_path, monkeypatch):
    dbfile, ids = _prepare_db(tmp_path)
    reynolds_list = [30_000.0, 100_000.0, 500_000.0]
    calls: list[tuple[str, float]] = []

    def fake_run(_exe, _geom, **kwargs):
        calls.append((kwargs["airfoil_name"], float(kwargs["reynolds"])))
        return SimpleNamespace(
            polar=SimpleNamespace(
                name=f"{kwargs['airfoil_name']} · Re {float(kwargs['reynolds']):,.0f}",
                points=[(0.0, 0.1, 0.01), (4.0, 0.5, 0.02)],
                created_utc="2027-01-01T00:00:00Z",
            )
        )

    monkeypatch.setattr("src.polar_batch.run_xfoil_polar", fake_run)
    worker = BatchPolarWorker(
        dbfile,
        ids,
        "Xfoil.exe",
        XfoilSettings(),
        reynolds_list=reynolds_list,
        alpha_start=-2.0,
        alpha_end=4.0,
        alpha_step=1.0,
    )
    progress: list[tuple[int, int, str, float]] = []
    finished: list[tuple] = []
    worker.progress.connect(lambda d, t, n, r: progress.append((d, t, n, r)))
    worker.batch_finished.connect(lambda *args: finished.append(args))
    worker.run()

    assert calls == [
        ("Batch A", 30_000.0),
        ("Batch A", 100_000.0),
        ("Batch A", 500_000.0),
        ("Batch B", 30_000.0),
        ("Batch B", 100_000.0),
        ("Batch B", 500_000.0),
    ]
    assert finished == [(6, 0, False, [])]
    assert progress[0] == (0, 6, "Batch A", 30_000.0)
    assert progress[3] == (3, 6, "Batch B", 30_000.0)
    assert [p[0] for p in progress] == [0, 1, 2, 3, 4, 5]
    assert all(p[1] == 6 for p in progress)

    conn = db.connect(dbfile)
    try:
        assert db.count_polars(conn) == 6
        for aid in ids:
            res = conn.execute(
                "SELECT reynolds FROM polars WHERE airfoil_id = ? ORDER BY reynolds",
                (aid,),
            ).fetchall()
            assert [float(r[0]) for r in res] == reynolds_list
        assert db.list_airfoils_without_polars(conn) == []
    finally:
        conn.close()


def test_batch_worker_default_single_reynolds_and_failure_continues(tmp_path, monkeypatch):
    dbfile, ids = _prepare_db(tmp_path)

    def fake_run(_exe, _geom, **kwargs):
        if kwargs["airfoil_name"] == "Batch A":
            raise RuntimeError("XFOIL failed")
        return SimpleNamespace(
            polar=SimpleNamespace(
                name="Batch B polar",
                points=[(0.0, 0.1, 0.01)],
                created_utc="2027-01-01T00:00:00Z",
            )
        )

    monkeypatch.setattr("src.polar_batch.run_xfoil_polar", fake_run)
    worker = BatchPolarWorker(dbfile, ids, "Xfoil.exe", XfoilSettings(), reynolds=200_000.0)
    finished: list[tuple] = []
    worker.batch_finished.connect(lambda *args: finished.append(args))
    worker.run()

    assert worker.reynolds_list == [200_000.0]
    computed, failed, cancelled, failures = finished[0]
    assert computed == 1
    assert failed == 1
    assert cancelled is False
    assert failures and failures[0].startswith("Batch A at Re 200,000:")
    conn = db.connect(dbfile)
    try:
        assert db.count_polars(conn) == 1
    finally:
        conn.close()


def test_batch_worker_validates_reynolds_list(tmp_path):
    dbfile, ids = _prepare_db(tmp_path)
    with pytest.raises(ValueError):
        BatchPolarWorker(dbfile, ids, "Xfoil.exe", XfoilSettings(), reynolds_list=[])
    with pytest.raises(ValueError):
        BatchPolarWorker(dbfile, ids, "Xfoil.exe", XfoilSettings(), reynolds_list=[-1.0])
