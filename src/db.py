"""SQLite access layer for the airfoil library.

Kept independent from Qt so it can be reused by scripts and tests.
The GUI opens the database read/write (custom airfoils, edits, imports).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.geometry import NormalizedAirfoil
from src.polars import Polar, PolarPoint
from src.resources import runtime_db_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Source run: <project>/data/airfoils.db; frozen run: <exe_dir>/data/airfoils.db
# (copied from the bundled DB on first launch).
DEFAULT_DB_PATH = runtime_db_path()

USER_LIBRARY_CODE = -1
USER_LIBRARY_NAME = "User Airfoils"

SCHEMA_SQL = """
CREATE TABLE airfoils (
    id                 INTEGER PRIMARY KEY,   -- legacy database id (new rows auto-increment)
    name               TEXT NOT NULL UNIQUE,
    library_code       INTEGER NOT NULL,      -- -1 = user/custom airfoil, 0 = base library
    library_name       TEXT,
    note               TEXT,
    n_points           INTEGER NOT NULL,      -- points in the Selig polyline
    n_upper_raw        INTEGER NOT NULL,      -- legacy upper-surface points
    n_lower_raw        INTEGER NOT NULL,      -- legacy lower-surface points
    max_thickness_pct  REAL NOT NULL,
    max_thickness_x_pct REAL NOT NULL,
    max_camber_pct     REAL NOT NULL,
    max_camber_x_pct   REAL NOT NULL,
    te_gap_pct         REAL NOT NULL,
    min_thickness_pct  REAL NOT NULL,
    legacy_max_thickness_pct  REAL,           -- legacy MaxWidth (validation)
    legacy_max_camber_pct     REAL            -- legacy MaxCamber (validation)
);

CREATE TABLE coordinates (
    airfoil_id INTEGER NOT NULL REFERENCES airfoils(id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,              -- 0..n_points-1, Selig order
    x          REAL NOT NULL,                 -- normalised x/c
    y          REAL NOT NULL,                 -- normalised y/c
    PRIMARY KEY (airfoil_id, seq)
) WITHOUT ROWID;

CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX idx_airfoils_name_nocase ON airfoils (name COLLATE NOCASE);
CREATE INDEX idx_airfoils_thickness ON airfoils (max_thickness_pct);
CREATE INDEX idx_airfoils_camber ON airfoils (max_camber_pct);
"""

POLAR_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS polars (
    id                 INTEGER PRIMARY KEY,   -- legacy PolariHeader.Id or auto for custom
    airfoil_id         INTEGER NOT NULL REFERENCES airfoils(id) ON DELETE CASCADE,
    name               TEXT NOT NULL,
    source             TEXT NOT NULL DEFAULT 'legacy',   -- legacy | xfoil | imported
    polar_type         INTEGER NOT NULL DEFAULT 1,       -- 1, 2, 3 (analysis type)
    reynolds           REAL NOT NULL,
    mach               REAL NOT NULL DEFAULT 0.0,
    ncrit              REAL NOT NULL DEFAULT 9.0,
    alpha_min          REAL,
    alpha_max          REAL,
    point_count        INTEGER NOT NULL DEFAULT 0,
    note               TEXT,
    is_custom          INTEGER NOT NULL DEFAULT 0,       -- 1 = XFoil run / imported (deletable)
    legacy_re_raw      INTEGER,                         -- original PolariHeader.Re (kRe)
    legacy_nomod       INTEGER,
    created_utc        TEXT
);

CREATE TABLE IF NOT EXISTS polar_points (
    polar_id INTEGER NOT NULL REFERENCES polars(id) ON DELETE CASCADE,
    seq      INTEGER NOT NULL,
    alpha    REAL NOT NULL,     -- degrees
    cl       REAL,
    cd       REAL,
    cdp      REAL,
    cm       REAL,
    top_xtr  REAL,
    bot_xtr  REAL,
    PRIMARY KEY (polar_id, seq)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_polars_airfoil ON polars (airfoil_id);
CREATE INDEX IF NOT EXISTS idx_polars_reynolds ON polars (reynolds);
CREATE INDEX IF NOT EXISTS idx_polars_source ON polars (source);
CREATE INDEX IF NOT EXISTS idx_polars_airfoil_re ON polars (airfoil_id, reynolds);
"""

SUMMARY_COLUMNS = (
    "id, name, note, library_code, max_thickness_pct, max_thickness_x_pct, "
    "max_camber_pct, max_camber_x_pct, n_points, te_gap_pct"
)


@dataclass(frozen=True)
class AirfoilSummary:
    id: int
    name: str
    note: str | None
    library_code: int
    max_thickness_pct: float
    max_thickness_x_pct: float
    max_camber_pct: float
    max_camber_x_pct: float
    n_points: int
    te_gap_pct: float

    @property
    def is_custom(self) -> bool:
        """True for user-created / imported / modified airfoils (deletable)."""
        return self.library_code == USER_LIBRARY_CODE


def connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open the SQLite airfoil database read/write."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def connect_readonly(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open the database read-only."""
    path = Path(db_path).resolve()
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _row_to_summary(row: sqlite3.Row) -> AirfoilSummary:
    note = row["note"]
    if note is not None:
        note = str(note).strip() or None
    return AirfoilSummary(
        id=int(row["id"]),
        name=str(row["name"]),
        note=note,
        library_code=int(row["library_code"]),
        max_thickness_pct=float(row["max_thickness_pct"]),
        max_thickness_x_pct=float(row["max_thickness_x_pct"]),
        max_camber_pct=float(row["max_camber_pct"]),
        max_camber_x_pct=float(row["max_camber_x_pct"]),
        n_points=int(row["n_points"]),
        te_gap_pct=float(row["te_gap_pct"]),
    )


# --------------------------------------------------------------------------- #
# Read helpers
# --------------------------------------------------------------------------- #
def list_airfoils(conn: sqlite3.Connection) -> list[AirfoilSummary]:
    """Return every airfoil ordered case-insensitively by name."""
    rows = conn.execute(
        f"SELECT {SUMMARY_COLUMNS} FROM airfoils ORDER BY name COLLATE NOCASE, id"
    ).fetchall()
    return [_row_to_summary(r) for r in rows]


def search_airfoils(conn: sqlite3.Connection, query: str) -> list[AirfoilSummary]:
    """Case-insensitive substring search over airfoil names and notes."""
    q = query.strip()
    if not q:
        return list_airfoils(conn)
    escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    pattern = f"%{escaped}%"
    rows = conn.execute(
        f"SELECT {SUMMARY_COLUMNS} FROM airfoils "
        "WHERE name LIKE ? ESCAPE '\\' COLLATE NOCASE "
        "   OR IFNULL(note, '') LIKE ? ESCAPE '\\' COLLATE NOCASE "
        "ORDER BY name COLLATE NOCASE, id",
        (pattern, pattern),
    ).fetchall()
    return [_row_to_summary(r) for r in rows]


def get_airfoil(conn: sqlite3.Connection, airfoil_id: int) -> AirfoilSummary | None:
    row = conn.execute(
        f"SELECT {SUMMARY_COLUMNS} FROM airfoils WHERE id = ?", (airfoil_id,)
    ).fetchone()
    return _row_to_summary(row) if row else None


def find_by_name(conn: sqlite3.Connection, name: str) -> AirfoilSummary | None:
    """Case-insensitive exact-name lookup."""
    row = conn.execute(
        f"SELECT {SUMMARY_COLUMNS} FROM airfoils WHERE name = ? COLLATE NOCASE",
        (name.strip(),),
    ).fetchone()
    return _row_to_summary(row) if row else None


def load_coordinates(conn: sqlite3.Connection, airfoil_id: int) -> np.ndarray:
    """Load normalised Selig coordinates for one airfoil as an (N, 2) array."""
    rows = conn.execute(
        "SELECT x, y FROM coordinates WHERE airfoil_id = ? ORDER BY seq",
        (airfoil_id,),
    ).fetchall()
    return np.asarray([(r["x"], r["y"]) for r in rows], dtype=float)


def load_all_coordinates(conn: sqlite3.Connection) -> dict[int, np.ndarray]:
    """Load the Selig coordinates of every airfoil in one pass (id -> (N, 2))."""
    grouped: dict[int, list[tuple[float, float]]] = {}
    for aid, x, y in conn.execute(
        "SELECT airfoil_id, x, y FROM coordinates ORDER BY airfoil_id, seq"
    ):
        grouped.setdefault(int(aid), []).append((float(x), float(y)))
    return {aid: np.asarray(pts, dtype=float) for aid, pts in grouped.items()}


def count_airfoils(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM airfoils").fetchone()[0])


def count_custom_airfoils(conn: sqlite3.Connection) -> int:
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM airfoils WHERE library_code = ?",
            (USER_LIBRARY_CODE,),
        ).fetchone()[0]
    )


# --------------------------------------------------------------------------- #
# Write helpers (Management / Import / Process)
# --------------------------------------------------------------------------- #
def unique_name(conn: sqlite3.Connection, base: str) -> str:
    """Return ``base`` if free, otherwise ``base (copy)``, ``base (copy 2)``, ..."""
    base = base.strip()
    if not base:
        raise ValueError("airfoil name must not be empty")
    if find_by_name(conn, base) is None:
        return base
    candidate = f"{base} (copy)"
    n = 2
    while find_by_name(conn, candidate) is not None:
        candidate = f"{base} (copy {n})"
        n += 1
    return candidate


def create_airfoil(
    conn: sqlite3.Connection,
    name: str,
    note: str | None,
    geom: NormalizedAirfoil,
    *,
    library_code: int = USER_LIBRARY_CODE,
    library_name: str | None = None,
    n_upper_raw: int | None = None,
    n_lower_raw: int | None = None,
) -> int:
    """Insert a new airfoil + its normalised Selig coordinates; return the new id.

    Raises ``sqlite3.IntegrityError`` if the (case-insensitive) name is taken.
    """
    clean_name = " ".join(str(name).split())
    if not clean_name:
        raise ValueError("airfoil name must not be empty")
    if find_by_name(conn, clean_name) is not None:
        raise sqlite3.IntegrityError(f"an airfoil named {clean_name!r} already exists")
    clean_note = " ".join(str(note).split()) if note else None
    if clean_note == "":
        clean_note = None
    if library_name is None:
        library_name = USER_LIBRARY_NAME if library_code == USER_LIBRARY_CODE else f"library {library_code}"

    n_points = int(geom.selig.shape[0])
    with conn:
        cur = conn.execute(
            "INSERT INTO airfoils (name, library_code, library_name, note, n_points, "
            "n_upper_raw, n_lower_raw, max_thickness_pct, max_thickness_x_pct, "
            "max_camber_pct, max_camber_x_pct, te_gap_pct, min_thickness_pct, "
            "legacy_max_thickness_pct, legacy_max_camber_pct) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
            (
                clean_name,
                int(library_code),
                library_name,
                clean_note,
                n_points,
                int(n_upper_raw) if n_upper_raw is not None else n_points,
                int(n_lower_raw) if n_lower_raw is not None else n_points,
                round(float(geom.max_thickness_pct), 6),
                round(float(geom.max_thickness_x_pct), 6),
                round(float(geom.max_camber_pct), 6),
                round(float(geom.max_camber_x_pct), 6),
                round(float(geom.te_gap_pct), 6),
                round(float(geom.min_thickness_pct), 6),
            ),
        )
        new_id = int(cur.lastrowid)
        conn.executemany(
            "INSERT INTO coordinates (airfoil_id, seq, x, y) VALUES (?, ?, ?, ?)",
            [
                (new_id, seq, float(geom.selig[seq, 0]), float(geom.selig[seq, 1]))
                for seq in range(n_points)
            ],
        )
    return new_id


def update_airfoil(
    conn: sqlite3.Connection,
    airfoil_id: int,
    *,
    name: str | None = None,
    note: str | None = None,
    note_is_set: bool = False,
) -> None:
    """Rename an airfoil and/or change its note.

    Pass ``note_is_set=True`` to explicitly store ``note`` (including ``None``
    or an empty string to clear it).  Raises ``sqlite3.IntegrityError`` on a
    duplicate name.
    """
    fields: list[str] = []
    values: list[object] = []
    if name is not None:
        clean_name = " ".join(str(name).split())
        if not clean_name:
            raise ValueError("airfoil name must not be empty")
        existing = find_by_name(conn, clean_name)
        if existing is not None and existing.id != airfoil_id:
            raise sqlite3.IntegrityError(f"an airfoil named {clean_name!r} already exists")
        fields.append("name = ?")
        values.append(clean_name)
    if note_is_set:
        clean_note = " ".join(str(note).split()) if note else None
        fields.append("note = ?")
        values.append(clean_note or None)
    if not fields:
        return
    values.append(int(airfoil_id))
    with conn:
        conn.execute(f"UPDATE airfoils SET {', '.join(fields)} WHERE id = ?", values)


def duplicate_airfoil(
    conn: sqlite3.Connection, airfoil_id: int, new_name: str | None = None
) -> int:
    """Copy an airfoil (and its coordinates) as a new user airfoil; return new id."""
    row = conn.execute("SELECT * FROM airfoils WHERE id = ?", (airfoil_id,)).fetchone()
    if row is None:
        raise KeyError(f"airfoil {airfoil_id} not found")
    name = new_name.strip() if new_name else unique_name(conn, f"{row['name']} (copy)")
    if find_by_name(conn, name) is not None:
        raise sqlite3.IntegrityError(f"an airfoil named {name!r} already exists")

    with conn:
        cur = conn.execute(
            "INSERT INTO airfoils (name, library_code, library_name, note, n_points, "
            "n_upper_raw, n_lower_raw, max_thickness_pct, max_thickness_x_pct, "
            "max_camber_pct, max_camber_x_pct, te_gap_pct, min_thickness_pct, "
            "legacy_max_thickness_pct, legacy_max_camber_pct) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                name,
                USER_LIBRARY_CODE,
                USER_LIBRARY_NAME,
                row["note"],
                row["n_points"],
                row["n_upper_raw"],
                row["n_lower_raw"],
                row["max_thickness_pct"],
                row["max_thickness_x_pct"],
                row["max_camber_pct"],
                row["max_camber_x_pct"],
                row["te_gap_pct"],
                row["min_thickness_pct"],
                row["legacy_max_thickness_pct"],
                row["legacy_max_camber_pct"],
            ),
        )
        new_id = int(cur.lastrowid)
        conn.execute(
            "INSERT INTO coordinates (airfoil_id, seq, x, y) "
            "SELECT ?, seq, x, y FROM coordinates WHERE airfoil_id = ?",
            (new_id, int(airfoil_id)),
        )
    return new_id


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
        ).fetchone()
        is not None
    )


def _delete_airfoil_rows(conn: sqlite3.Connection, airfoil_id: int) -> None:
    """Delete one airfoil and everything that references it (caller transaction)."""
    # Explicit cascade so deletion also works on connections where
    # ``PRAGMA foreign_keys`` was not enabled or on older database copies.
    if _table_exists(conn, "polars"):
        if _table_exists(conn, "polar_points"):
            conn.execute(
                "DELETE FROM polar_points WHERE polar_id IN "
                "(SELECT id FROM polars WHERE airfoil_id = ?)",
                (airfoil_id,),
            )
        conn.execute("DELETE FROM polars WHERE airfoil_id = ?", (airfoil_id,))
    conn.execute("DELETE FROM coordinates WHERE airfoil_id = ?", (airfoil_id,))
    conn.execute("DELETE FROM airfoils WHERE id = ?", (airfoil_id,))


def delete_airfoil(conn: sqlite3.Connection, airfoil_id: int) -> None:
    """Delete any airfoil, its coordinates and all associated polars.

    The legacy source database is never modified; deleting a base-library row
    only affects the local ``data/airfoils.db`` copy.  Associated polar headers
    and polar points are removed in the same transaction (explicit cascade plus
    the schema's ``ON DELETE CASCADE`` foreign keys).
    """
    row = conn.execute(
        "SELECT id FROM airfoils WHERE id = ?", (airfoil_id,)
    ).fetchone()
    if row is None:
        raise KeyError(f"airfoil {airfoil_id} not found")
    with conn:
        _delete_airfoil_rows(conn, int(airfoil_id))


def delete_airfoils(conn: sqlite3.Connection, airfoil_ids: list[int]) -> int:
    """Delete several airfoils (and their polars) atomically; return count removed."""
    ids = [int(v) for v in airfoil_ids]
    if not ids:
        return 0
    existing = [
        aid
        for aid in ids
        if conn.execute("SELECT 1 FROM airfoils WHERE id = ?", (aid,)).fetchone() is not None
    ]
    if not existing:
        return 0
    with conn:
        for aid in existing:
            _delete_airfoil_rows(conn, aid)
    return len(existing)


def list_airfoils_without_polars(conn: sqlite3.Connection) -> list[AirfoilSummary]:
    """Return every airfoil that has no rows in the ``polars`` table."""
    if _table_exists(conn, "polars"):
        where = "WHERE NOT EXISTS (SELECT 1 FROM polars p WHERE p.airfoil_id = airfoils.id)"
    else:
        where = ""
    rows = conn.execute(
        f"SELECT {SUMMARY_COLUMNS} FROM airfoils {where} "
        "ORDER BY name COLLATE NOCASE, id"
    ).fetchall()
    return [_row_to_summary(r) for r in rows]


# --------------------------------------------------------------------------- #
# Phase 3C: polar CRUD
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PolarSummary:
    id: int
    airfoil_id: int
    airfoil_name: str
    name: str
    source: str
    polar_type: int
    reynolds: float
    mach: float
    ncrit: float
    point_count: int
    is_custom: bool
    alpha_min: float | None
    alpha_max: float | None
    note: str | None


def ensure_polar_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(POLAR_SCHEMA_SQL)
    conn.commit()


def _summary_from_row(row: sqlite3.Row) -> PolarSummary:
    return PolarSummary(
        id=int(row["id"]),
        airfoil_id=int(row["airfoil_id"]),
        airfoil_name=str(row["airfoil_name"]) if row["airfoil_name"] is not None else "",
        name=str(row["name"]),
        source=str(row["source"]),
        polar_type=int(row["polar_type"]),
        reynolds=float(row["reynolds"]),
        mach=float(row["mach"]),
        ncrit=float(row["ncrit"]),
        point_count=int(row["point_count"]),
        is_custom=bool(row["is_custom"]),
        alpha_min=None if row["alpha_min"] is None else float(row["alpha_min"]),
        alpha_max=None if row["alpha_max"] is None else float(row["alpha_max"]),
        note=row["note"],
    )


_SUMMARY_SELECT = (
    "SELECT p.id, p.airfoil_id, a.name AS airfoil_name, p.name, p.source, p.polar_type, "
    "p.reynolds, p.mach, p.ncrit, p.point_count, p.is_custom, p.alpha_min, p.alpha_max, p.note "
    "FROM polars p JOIN airfoils a ON a.id = p.airfoil_id "
)


def list_polars(
    conn: sqlite3.Connection,
    airfoil_id: int | None = None,
    *,
    custom_only: bool = False,
    source: str | None = None,
    search: str | None = None,
) -> list[PolarSummary]:
    """List polar headers (joined with airfoil names), newest/custom last."""
    clauses: list[str] = []
    params: list[object] = []
    if airfoil_id is not None:
        clauses.append("p.airfoil_id = ?")
        params.append(int(airfoil_id))
    if custom_only:
        clauses.append("p.is_custom = 1")
    if source is not None:
        clauses.append("p.source = ?")
        params.append(str(source))
    if search:
        clauses.append("(a.name LIKE ? COLLATE NOCASE OR p.name LIKE ? COLLATE NOCASE)")
        pattern = f"%{search}%"
        params.extend([pattern, pattern])
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        _SUMMARY_SELECT + where + " ORDER BY a.name COLLATE NOCASE, p.airfoil_id, p.reynolds, p.polar_type, p.id",
        params,
    ).fetchall()
    return [_summary_from_row(r) for r in rows]


def get_polar_summary(conn: sqlite3.Connection, polar_id: int) -> PolarSummary | None:
    row = conn.execute(_SUMMARY_SELECT + "WHERE p.id = ?", (int(polar_id),)).fetchone()
    return _summary_from_row(row) if row else None


def airfoil_ids_with_polars(conn: sqlite3.Connection) -> set[int]:
    return {int(r[0]) for r in conn.execute("SELECT DISTINCT airfoil_id FROM polars").fetchall()}


def polar_reynolds_values(conn: sqlite3.Connection, airfoil_id: int | None = None) -> list[float]:
    if airfoil_id is None:
        rows = conn.execute("SELECT DISTINCT reynolds FROM polars ORDER BY reynolds").fetchall()
    else:
        rows = conn.execute(
            "SELECT DISTINCT reynolds FROM polars WHERE airfoil_id = ? ORDER BY reynolds",
            (int(airfoil_id),),
        ).fetchall()
    return [float(r[0]) for r in rows]


def find_polar_at_re(
    conn: sqlite3.Connection,
    airfoil_id: int,
    reynolds: float,
    *,
    rel_tol: float = 1e-4,
    abs_tol: float = 0.5,
) -> PolarSummary | None:
    """Return the best polar of ``airfoil_id`` at ``reynolds`` (custom preferred, then legacy).

    ``None`` when that airfoil has no polar at (approximately) that Reynolds number.
    """
    tol = max(float(abs_tol), float(rel_tol) * abs(float(reynolds)))
    candidates = [
        s for s in list_polars(conn, int(airfoil_id))
        if s.point_count > 0 and abs(s.reynolds - float(reynolds)) <= tol
    ]
    if not candidates:
        return None
    # Newest custom/XFoil/imported polar at this Re wins; otherwise newest legacy polar.
    candidates.sort(key=lambda s: (0 if s.is_custom else 1, -s.id))
    return candidates[0]


def count_polars(conn: sqlite3.Connection, *, custom_only: bool = False) -> int:
    if custom_only:
        return int(conn.execute("SELECT COUNT(*) FROM polars WHERE is_custom = 1").fetchone()[0])
    return int(conn.execute("SELECT COUNT(*) FROM polars").fetchone()[0])


def _coerce_point(p: PolarPoint | dict | tuple | list) -> PolarPoint:
    if isinstance(p, PolarPoint):
        return p
    if isinstance(p, dict):
        return PolarPoint(**{k: p.get(k) for k in ("alpha", "cl", "cd", "cdp", "cm", "top_xtr", "bot_xtr")})
    vals = list(p) + [None] * 7
    return PolarPoint(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6])


def save_polar(
    conn: sqlite3.Connection,
    airfoil_id: int,
    name: str,
    points: list[PolarPoint] | list[tuple],
    *,
    source: str = "xfoil",
    polar_type: int = 1,
    reynolds: float,
    mach: float = 0.0,
    ncrit: float = 9.0,
    note: str | None = None,
    is_custom: bool = True,
    created_utc: str | None = None,
    polar_id: int | None = None,
    legacy_re_raw: int | None = None,
    legacy_nomod: int | None = None,
) -> int:
    """Insert a polar header + all points; returns the new polar id."""
    clean_name = " ".join(str(name).split())
    if not clean_name:
        raise ValueError("polar name must not be empty")
    if float(reynolds) <= 0:
        raise ValueError("polar Reynolds number must be > 0")
    pts: list[PolarPoint] = []
    for p in points:
        q = _coerce_point(p)
        a = float(q.alpha)
        if not np.isfinite(a):
            continue
        def _opt(v):
            return None if v is None or not np.isfinite(float(v)) else float(v)
        cl_v, cd_v = _opt(q.cl), _opt(q.cd)
        if cl_v is None or cd_v is None:
            continue  # alpha/CL/CD are required polar point values
        pts.append(PolarPoint(a, cl_v, cd_v, _opt(q.cdp), _opt(q.cm), _opt(q.top_xtr), _opt(q.bot_xtr)))
    if not pts:
        raise ValueError("polar must contain at least one valid point")
    pts.sort(key=lambda q: q.alpha)
    alpha_min = min(p.alpha for p in pts)
    alpha_max = max(p.alpha for p in pts)
    clean_note = " ".join(str(note).split()) if note else None
    clean_note = clean_note or None
    now = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cols = (
        "airfoil_id", "name", "source", "polar_type", "reynolds", "mach", "ncrit",
        "alpha_min", "alpha_max", "point_count", "note", "is_custom",
        "legacy_re_raw", "legacy_nomod", "created_utc",
    )
    vals = (
        int(airfoil_id), clean_name, str(source), int(polar_type), float(reynolds),
        float(mach), float(ncrit), float(alpha_min), float(alpha_max), len(pts),
        clean_note, 1 if is_custom else 0,
        legacy_re_raw, legacy_nomod, now,
    )
    with conn:
        if polar_id is not None:
            cur = conn.execute(
                f"INSERT INTO polars (id, {', '.join(cols)}) VALUES (?, {', '.join('?' for _ in cols)})",
                (int(polar_id),) + vals,
            )
            new_id = int(polar_id)
        else:
            cur = conn.execute(
                f"INSERT INTO polars ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                vals,
            )
            new_id = int(cur.lastrowid)
        conn.executemany(
            "INSERT INTO polar_points (polar_id, seq, alpha, cl, cd, cdp, cm, top_xtr, bot_xtr) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (new_id, seq, float(p.alpha), p.cl, p.cd, p.cdp, p.cm, p.top_xtr, p.bot_xtr)
                for seq, p in enumerate(pts)
            ],
        )
    return new_id


def load_polar(conn: sqlite3.Connection, polar_id: int) -> Polar | None:
    row = conn.execute(
        "SELECT p.*, a.name AS airfoil_name FROM polars p JOIN airfoils a ON a.id = p.airfoil_id WHERE p.id = ?",
        (int(polar_id),),
    ).fetchone()
    if row is None:
        return None
    pts = [
        PolarPoint(
            alpha=float(r["alpha"]), cl=r["cl"], cd=r["cd"], cdp=r["cdp"], cm=r["cm"],
            top_xtr=r["top_xtr"], bot_xtr=r["bot_xtr"],
        )
        for r in conn.execute(
            "SELECT alpha, cl, cd, cdp, cm, top_xtr, bot_xtr FROM polar_points WHERE polar_id = ? ORDER BY seq",
            (int(polar_id),),
        ).fetchall()
    ]
    return Polar(
        id=int(row["id"]), airfoil_id=int(row["airfoil_id"]), name=str(row["name"]),
        airfoil_name=str(row["airfoil_name"]), source=str(row["source"]),
        polar_type=int(row["polar_type"]), reynolds=float(row["reynolds"]),
        mach=float(row["mach"]), ncrit=float(row["ncrit"]), points=pts,
        note=row["note"], is_custom=bool(row["is_custom"]), created_utc=row["created_utc"],
    )


def delete_polar(conn: sqlite3.Connection, polar_id: int, *, allow_legacy: bool = False) -> None:
    """Delete a custom/imported/XFoil polar (legacy ingested polars are protected)."""
    row = conn.execute("SELECT is_custom FROM polars WHERE id = ?", (int(polar_id),)).fetchone()
    if row is None:
        raise KeyError(f"polar {polar_id} not found")
    if not int(row["is_custom"]) and not allow_legacy:
        raise ValueError("Legacy polars are read-only reference data; only custom/imported polars can be deleted.")
    with conn:
        conn.execute("DELETE FROM polar_points WHERE polar_id = ?", (int(polar_id),))
        conn.execute("DELETE FROM polars WHERE id = ?", (int(polar_id),))
