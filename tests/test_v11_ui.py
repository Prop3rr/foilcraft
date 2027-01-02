"""Offscreen Qt tests for v1.1 table sorting and ProcessDialog sliders."""

from __future__ import annotations

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from src import db  # noqa: E402
from src.dialogs import ProcessDialog  # noqa: E402
from src.geometry import SimilarityResult, generate_naca4, normalize_airfoil  # noqa: E402


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication(sys.argv[:1])
    return instance


def _summary(aid: int, name: str, thickness: float, camber: float) -> db.AirfoilSummary:
    return db.AirfoilSummary(
        id=aid,
        name=name,
        note=None,
        library_code=-1,
        max_thickness_pct=thickness,
        max_thickness_x_pct=30.0,
        max_camber_pct=camber,
        max_camber_x_pct=40.0,
        n_points=201,
        te_gap_pct=0.0,
    )


def test_airfoil_table_model_numeric_sorting_and_similarity(app):
    from src.main import AirfoilTableModel

    model = AirfoilTableModel()
    rows = [
        _summary(1, "Zeta", 9.0, 3.0),
        _summary(2, "Alpha", 12.5, 1.0),
        _summary(3, "Mid", 10.0, 2.5),
    ]
    sim = {
        1: SimilarityResult(rmse=0.01, thickness_diff_pct=1.0, camber_diff_pct=0.5, score=0.05),
        2: SimilarityResult(rmse=0.0, thickness_diff_pct=0.0, camber_diff_pct=0.0, score=0.0),
        3: SimilarityResult(rmse=0.02, thickness_diff_pct=2.0, camber_diff_pct=1.0, score=0.10),
    }
    model.set_rows(rows, similarity=sim)
    assert [a.name for a in model.rows()] == ["Alpha", "Mid", "Zeta"]

    model.sort(AirfoilTableModel.THICKNESS_COLUMN, Qt.SortOrder.DescendingOrder)
    assert [a.name for a in model.rows()] == ["Alpha", "Mid", "Zeta"]
    model.sort(AirfoilTableModel.THICKNESS_COLUMN, Qt.SortOrder.AscendingOrder)
    assert [a.name for a in model.rows()] == ["Zeta", "Mid", "Alpha"]

    model.sort(AirfoilTableModel.CAMBER_COLUMN, Qt.SortOrder.DescendingOrder)
    assert [a.name for a in model.rows()] == ["Zeta", "Mid", "Alpha"]

    model.sort(AirfoilTableModel.SIMILARITY_COLUMN, Qt.SortOrder.DescendingOrder)
    assert [a.name for a in model.rows()] == ["Alpha", "Zeta", "Mid"]
    idx = model.index(0, AirfoilTableModel.SIMILARITY_COLUMN)
    assert model.data(idx, Qt.ItemDataRole.DisplayRole) == "100.0%"
    assert model.data(
        model.index(0, AirfoilTableModel.THICKNESS_COLUMN), Qt.ItemDataRole.DisplayRole
    ) == "12.5%"
    assert model.data(
        model.index(0, AirfoilTableModel.CAMBER_COLUMN), Qt.ItemDataRole.DisplayRole
    ) == "1.0%"


def test_process_dialog_uses_position_sliders_with_live_preview(app):
    import numpy as np

    beta = np.linspace(0.0, np.pi, 100)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * 0.12 * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
    )
    upper = list(zip(x * 100.0, yt * 100.0))
    lower = list(zip(x * 100.0, -yt * 100.0))
    geom = normalize_airfoil(upper, lower)
    summary = _summary(1, "NACA 0012", geom.max_thickness_pct, geom.max_camber_pct)
    dlg = ProcessDialog(None, summary, geom, existing_names={"NACA 0012"})
    assert hasattr(dlg, "thickness_pos_slider")
    assert hasattr(dlg, "camber_pos_slider")
    assert not hasattr(dlg, "thickness_pos_spin")
    assert not hasattr(dlg, "camber_pos_spin")

    before = np.array(dlg._modified.selig, copy=True)
    dlg.thickness_pos_slider.setValue(450)
    after = dlg._modified.selig
    assert dlg.thickness_pos_readout.text() == "45.0 %"
    assert not np.allclose(before, after)
    assert dlg._modified.max_thickness_pct == pytest.approx(geom.max_thickness_pct, abs=0.2)
    dlg.close()


def test_generate_missing_polars_uses_full_reynolds_sweep(tmp_path, app, monkeypatch):
    from src.main import MainWindow, STANDARD_POLAR_REYNOLDS

    dbfile = tmp_path / "missing.db"
    conn = db.connect(dbfile)
    conn.executescript(db.SCHEMA_SQL)
    conn.executescript(db.POLAR_SCHEMA_SQL)
    geom = generate_naca4(2.0, 4.0, 12.0)
    aid = db.create_airfoil(conn, "Missing Polars", None, geom)
    conn.commit()
    conn.close()

    win = MainWindow(dbfile)
    try:
        captured = {}

        def fake_start(ids, *, reynolds_list=None):
            captured["ids"] = list(ids)
            captured["reynolds"] = list(reynolds_list or [])

        monkeypatch.setattr(
            QMessageBox,
            "question",
            staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes),
        )
        monkeypatch.setattr(win, "_start_batch_polars", fake_start)
        win._generate_missing_polars()
        assert captured["ids"] == [aid]
        assert captured["reynolds"] == [float(v) for v in STANDARD_POLAR_REYNOLDS]
        assert len(captured["reynolds"]) == 20
    finally:
        win.close()
