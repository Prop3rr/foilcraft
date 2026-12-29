"""Airfoil coordinate file import/export (Qt-independent).

Supported text formats
----------------------
* **Selig** – one block of ``x y`` pairs running trailing edge → leading edge
  → trailing edge (standard Selig format read by XFoil and other airfoil tools).
* **Lednicer** – two blocks separated by a blank line: upper surface
  (TE → LE) then lower surface (LE → TE).

Both ``.dat`` and ``.cor`` files are accepted; the format is detected
automatically.  Exports write Selig ``.dat`` files and unit-chord DXF outlines
(via :mod:`ezdxf`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.geometry import split_selig

__all__ = [
    "ParsedAirfoilFile",
    "parse_airfoil_text",
    "parse_pro_text",
    "read_airfoil_file",
    "import_airfoil_file",
    "normalize_parsed_airfoil",
    "format_selig_dat",
    "export_selig_dat",
    "format_lednicer",
    "export_lednicer_cor",
    "format_pro",
    "export_pro",
    "format_koo",
    "export_koo",
    "format_txt_table",
    "export_txt",
    "export_dxf_outline",
]


@dataclass(frozen=True)
class ParsedAirfoilFile:
    """Raw upper/lower surfaces parsed from a coordinate file."""

    name: str
    format: str  # "selig" or "lednicer"
    upper_points: list[tuple[float, float]]
    lower_points: list[tuple[float, float]]

    @property
    def n_points(self) -> int:
        return len(self.upper_points) + len(self.lower_points)


def _parse_numeric_line(line: str) -> list[float] | None:
    """Return floats if the line consists purely of numbers, else ``None``."""
    tokens = line.replace(",", " ").replace("\t", " ").split()
    if not tokens:
        return None
    values: list[float] = []
    for tok in tokens:
        try:
            values.append(float(tok))
        except ValueError:
            return None
    return values


def _looks_te_to_le(block: Sequence[tuple[float, float]]) -> bool:
    return len(block) >= 2 and block[0][0] > block[-1][0]


def parse_airfoil_text(text: str, default_name: str = "Imported airfoil") -> ParsedAirfoilFile:
    """Parse Selig or Lednicer coordinate text into upper/lower surfaces.

    Raises ``ValueError`` when no usable coordinate pairs are found.
    """
    name: str | None = None
    blocks: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    seen_coordinates = False

    def flush() -> None:
        nonlocal current
        if current:
            blocks.append(current)
            current = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "//", ";", "%", "!")):
            flush()
            continue
        values = _parse_numeric_line(line)
        if values is None:
            # Text line: use the first one before any coordinates as the name.
            if name is None and not seen_coordinates and not blocks and not current:
                name = line
            continue
        if len(values) >= 2:
            current.append((float(values[0]), float(values[1])))
            seen_coordinates = True
        else:
            # A lone number is usually a point count / block header; treat it
            # as a block boundary and ignore it.
            flush()

    flush()
    usable = [b for b in blocks if len(b) >= 2]
    if not usable:
        raise ValueError("No coordinate pairs found in the file.")
    name = (name or default_name).strip() or default_name

    if len(usable) == 1:
        points = usable[0]
        xs = np.asarray([p[0] for p in points], dtype=float)
        i_le = int(np.argmin(xs))
        if i_le == 0 or i_le == len(points) - 1:
            raise ValueError(
                "Single-block file has no leading-edge turn; expected Selig order "
                "(trailing edge -> leading edge -> trailing edge)."
            )
        return ParsedAirfoilFile(
            name=name,
            format="selig",
            upper_points=list(points[: i_le + 1]),
            lower_points=list(points[i_le:]),
        )

    # Multiple blocks: Lednicer (upper block TE -> LE, lower block LE -> TE).
    big = [b for b in usable if len(b) >= 3]
    if len(big) >= 2:
        b0, b1 = big[0], big[1]
        if _looks_te_to_le(b0) and not _looks_te_to_le(b1):
            upper, lower = b0, b1
            return ParsedAirfoilFile(name, "lednicer", list(upper), list(lower))
        if _looks_te_to_le(b1) and not _looks_te_to_le(b0):
            return ParsedAirfoilFile(name, "lednicer", list(b1), list(b0))

    # Fallback: blank lines inside a Selig file – join blocks and parse as Selig.
    points = [p for b in usable for p in b]
    xs = np.asarray([p[0] for p in points], dtype=float)
    i_le = int(np.argmin(xs))
    if 0 < i_le < len(points) - 1:
        return ParsedAirfoilFile(
            name=name,
            format="selig",
            upper_points=list(points[: i_le + 1]),
            lower_points=list(points[i_le:]),
        )
    raise ValueError(
        "Unrecognised coordinate layout (neither Selig nor Lednicer could be detected)."
    )


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def read_airfoil_file(path: str | Path) -> ParsedAirfoilFile:
    """Read and parse a coordinate file.

    Supports ``.pro`` (key/value header + coordinates) as well as
    ``.dat``, ``.cor``, ``.koo`` and ``.txt`` files containing Selig or
    Lednicer coordinate blocks.  The name defaults to the file stem.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Coordinate file not found: {p}")
    text = _read_text(p)
    if p.suffix.lower() == ".pro":
        return parse_pro_text(text, default_name=p.stem)
    return parse_airfoil_text(text, default_name=p.stem)


def normalize_parsed_airfoil(
    parsed: ParsedAirfoilFile,
    *,
    adjust: bool = True,
    n_side: int | None = None,
):
    """Normalise a parsed file to a :class:`NormalizedAirfoil`.

    ``adjust=True`` performs the full coordinates adjustment (LE at origin,
    chord line rotated to y=0, unit chord, cosine-resampled 201 points).
    ``adjust=False`` preserves the imported chord-line orientation.
    """
    from src.geometry import DEFAULT_POINTS_PER_SIDE, normalize_airfoil

    return normalize_airfoil(
        parsed.upper_points,
        parsed.lower_points,
        n_side=DEFAULT_POINTS_PER_SIDE if n_side is None else n_side,
        adjust_chord=bool(adjust),
    )


def import_airfoil_file(
    path: str | Path,
    *,
    n_side: int | None = None,
    adjust: bool = True,
):
    """Parse a file and normalise it to Selig format; returns ``(parsed, normalized)``."""
    parsed = read_airfoil_file(path)
    return parsed, normalize_parsed_airfoil(parsed, adjust=adjust, n_side=n_side)


# --------------------------------------------------------------------------- #
# .PRO format (key=value header + coordinate block)
# --------------------------------------------------------------------------- #
def parse_pro_text(text: str, default_name: str = "Imported airfoil") -> ParsedAirfoilFile:
    """Parse a ``.PRO`` exchange file.

    Header lines are ``KEY=VALUE`` (``NAME``, ``NOTE``, ``POINTS``, ``FORMAT``)
    and comments start with ``;``, ``#`` or ``//``.  The coordinate section may
    be Selig (one block, TE → LE → TE) or Lednicer (two blocks separated by a
    blank line).  If no ``NAME`` key exists the first plain text line is used.
    """
    meta: dict[str, str] = {}
    name: str | None = None
    coord_lines: list[str] = []
    seen_coords = False

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith((";", "#", "//", "!")):
            coord_lines.append("")
            continue
        if not seen_coords:
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_ ]*)\s*[=:]\s*(.*)$", line)
            if m:
                meta[m.group(1).strip().upper()] = m.group(2).strip()
                continue
        values = _parse_numeric_line(line)
        if values is not None and len(values) >= 1:
            # Coordinate rows have two numbers; a lone count line is skipped.
            if len(values) >= 2:
                seen_coords = True
                coord_lines.append(line)
            continue
        if not seen_coords and name is None:
            name = line

    name = meta.get("NAME") or name or default_name
    name = name.strip() or default_name
    if not coord_lines:
        raise ValueError("No coordinate pairs found in the .PRO file.")
    inner = parse_airfoil_text("\n".join(coord_lines), default_name=name)
    return ParsedAirfoilFile(
        name=name,
        format="pro",
        upper_points=inner.upper_points,
        lower_points=inner.lower_points,
    )


def format_pro(name: str, selig: np.ndarray, note: str | None = None, *, decimals: int = 7) -> str:
    """Format ``.PRO`` exchange text (key=value header + Selig coords)."""
    arr = np.asarray(selig, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError("Selig coordinates must be an (N, 2) array with N >= 3")
    clean_name = " ".join(str(name).split()) or "Unnamed airfoil"
    clean_note = " ".join(str(note).split()) if note else ""
    header = [
        "; Foilcraft airfoil exchange file (.PRO)",
        f"NAME={clean_name}",
        f"NOTE={clean_note}",
        f"POINTS={arr.shape[0]}",
        "FORMAT=SELIG",
        "; x/c y/c   (unit chord, upper TE -> LE -> lower TE)",
    ]
    fmt = f"{{:.{int(decimals)}f}} {{:.{int(decimals)}f}}"
    body = [fmt.format(float(x), float(y)) for x, y in arr]
    return "\n".join(header + body) + "\n"


def export_pro(
    path: str | Path, name: str, selig: np.ndarray, note: str | None = None, *, decimals: int = 7
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(format_pro(name, selig, note, decimals=decimals), encoding="utf-8", newline="\n")
    return p


# --------------------------------------------------------------------------- #
# Lednicer / .COR, .KOO and .TXT exports
# --------------------------------------------------------------------------- #
def format_lednicer(name: str, selig: np.ndarray, *, decimals: int = 7) -> str:
    """Format coordinates as Lednicer (two blocks: upper TE→LE, then lower LE→TE)."""
    arr = np.asarray(selig, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 5 or arr.shape[0] % 2 == 0:
        raise ValueError("Selig coordinates must be an odd-length (N, 2) array (N >= 5)")
    grid, y_upper, y_lower = split_selig(arr)
    header = " ".join(str(name).split()) or "Unnamed airfoil"
    fmt = f"{{:.{int(decimals)}f}} {{:.{int(decimals)}f}}"
    upper_lines = [fmt.format(float(x), float(y)) for x, y in zip(grid[::-1], y_upper[::-1])]
    lower_lines = [fmt.format(float(x), float(y)) for x, y in zip(grid, y_lower)]
    return "\n".join([header] + upper_lines + [""] + lower_lines) + "\n"


def export_lednicer_cor(
    path: str | Path, name: str, selig: np.ndarray, *, decimals: int = 7
) -> Path:
    """Export a ``.COR`` file as Lednicer per-surface coordinate blocks."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(format_lednicer(name, selig, decimals=decimals), encoding="utf-8", newline="\n")
    return p


def format_koo(name: str, selig: np.ndarray, *, decimals: int = 7) -> str:
    """Format a ``.KOO`` coordinate file (name line followed by Selig ``x y`` pairs)."""
    return format_selig_dat(name, selig, decimals=decimals)


def export_koo(path: str | Path, name: str, selig: np.ndarray, *, decimals: int = 7) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(format_koo(name, selig, decimals=decimals), encoding="utf-8", newline="\n")
    return p


def format_txt_table(name: str, selig: np.ndarray, *, decimals: int = 7) -> str:
    """Format a readable ``.TXT`` table: name, header row, then ``x y`` pairs."""
    arr = np.asarray(selig, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError("Selig coordinates must be an (N, 2) array with N >= 3")
    header = " ".join(str(name).split()) or "Unnamed airfoil"
    fmt = f"{{:.{int(decimals)}f}}\t{{:.{int(decimals)}f}}"
    lines = [header, "# x/c\ty/c"] + [fmt.format(float(x), float(y)) for x, y in arr]
    return "\n".join(lines) + "\n"


def export_txt(path: str | Path, name: str, selig: np.ndarray, *, decimals: int = 7) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(format_txt_table(name, selig, decimals=decimals), encoding="utf-8", newline="\n")
    return p


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def format_selig_dat(name: str, selig: np.ndarray, *, decimals: int = 7) -> str:
    """Format coordinates as a Selig ``.dat`` file (name line + ``x y`` pairs)."""
    arr = np.asarray(selig, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError("Selig coordinates must be an (N, 2) array with N >= 3")
    header = " ".join(str(name).split()) or "Unnamed airfoil"
    fmt = f"{{:.{int(decimals)}f}} {{:.{int(decimals)}f}}"
    lines = [header] + [fmt.format(float(x), float(y)) for x, y in arr]
    return "\n".join(lines) + "\n"


def export_selig_dat(path: str | Path, name: str, selig: np.ndarray, *, decimals: int = 7) -> Path:
    """Write a Selig ``.dat`` file and return its path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(format_selig_dat(name, selig, decimals=decimals), encoding="utf-8", newline="\n")
    return p


def export_dxf_outline(
    path: str | Path,
    selig: np.ndarray,
    *,
    layer: str = "AIRFOIL",
    closed: bool = True,
) -> Path:
    """Export a unit-chord DXF outline (closed LWPOLYLINE on ``layer``).

    The coordinates are the normalised Selig coordinates (chord = 1.0), so the
    DXF is drawn 1:1 in chord units; scale it in the CAD application as needed.
    """
    import ezdxf

    arr = np.asarray(selig, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError("Selig coordinates must be an (N, 2) array with N >= 3")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    doc = ezdxf.new("R2000", setup=True)
    if layer not in doc.layers:
        doc.layers.add(layer, color=5)
    msp = doc.modelspace()
    msp.add_lwpolyline(
        [(float(x), float(y)) for x, y in arr],
        close=closed,
        dxfattribs={"layer": layer},
    )
    doc.header["$INSUNITS"] = 0  # unitless: 1 drawing unit = 1 chord
    doc.saveas(str(p))
    return p
