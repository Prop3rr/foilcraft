"""Polar parsing, XFoil runner, aerodynamic calculations and settings (Qt-free).

Used by :mod:`src.polar_dialog`, :mod:`src.db` polar CRUD and the CLI tests.
All functions here are pure Python / NumPy-free except for optional math helpers,
so they are unit-tested with pytest without Qt.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "PolarPoint",
    "Polar",
    "CpDistribution",
    "XfoilSettings",
    "XfoilError",
    "XfoilTimeoutError",
    "XfoilPolarResult",
    "XfoilCpResult",
    "parse_pol_text",
    "parse_pol_file",
    "format_pol",
    "export_polars_pol",
    "export_polars_csv",
    "parse_cp_text",
    "glide_ratio_points",
    "interpolate_cl",
    "interpolate_point",
    "polar_metrics",
    "polar_label",
    "build_xfoil_polar_script",
    "build_xfoil_cp_script",
    "run_command_with_timeout",
    "run_xfoil_polar",
    "run_xfoil_cp",
    "default_xfoil_settings",
    "xfoil_settings_to_dict",
    "xfoil_settings_from_dict",
    "save_xfoil_settings",
    "load_xfoil_settings",
]


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class PolarPoint:
    alpha: float
    cl: float | None = None
    cd: float | None = None
    cdp: float | None = None
    cm: float | None = None
    top_xtr: float | None = None
    bot_xtr: float | None = None


@dataclass
class Polar:
    name: str
    source: str = "legacy"          # legacy | xfoil | imported
    polar_type: int = 1             # analysis type 1 / 2 / 3
    reynolds: float = 0.0
    mach: float = 0.0
    ncrit: float = 9.0
    points: list[PolarPoint] = field(default_factory=list)
    airfoil_id: int | None = None
    id: int | None = None
    note: str | None = None
    is_custom: bool = False
    created_utc: str | None = None
    airfoil_name: str | None = None

    @property
    def point_count(self) -> int:
        return len(self.points)

    @property
    def alpha_min(self) -> float | None:
        return min((p.alpha for p in self.points), default=None)

    @property
    def alpha_max(self) -> float | None:
        return max((p.alpha for p in self.points), default=None)


@dataclass(frozen=True)
class CpDistribution:
    contour: list[tuple[float, float]]          # (x, Cp) around the airfoil
    upper: list[tuple[float, float]]            # (x, Cp) sorted by x ascending
    lower: list[tuple[float, float]]            # (x, Cp) sorted by x ascending


# --------------------------------------------------------------------------- #
# .pol parsing / writing (standard XFoil text format)
# --------------------------------------------------------------------------- #
def _try_floats(line: str) -> list[float] | None:
    tokens = line.replace(",", " ").replace("\t", " ").split()
    if len(tokens) < 2:
        return None
    values: list[float] = []
    for tok in tokens:
        # Reject pure header tokens; allow Fortran D exponents.
        try:
            values.append(float(tok.replace("D", "E").replace("d", "e")))
        except ValueError:
            return None
    return values


def _normalize_fortran_exponents(line: str) -> str:
    return re.sub(r"([0-9.]+)\s*[eE]\s*([+-]?\d+)", r"\1e\2", line)


def _parse_header_fragment(line: str, meta: dict[str, Any]) -> None:
    norm = _normalize_fortran_exponents(line)
    m = re.search(r"Calculated\s+polar\s+for\s*:\s*(.+)", norm, re.I)
    if m:
        meta["name"] = m.group(1).strip()
        return
    m = re.search(r"Airfoil\s*:\s*(.+)", norm, re.I)
    if m and "name" not in meta:
        meta["name"] = m.group(1).strip()
        return
    m = re.search(r"\bRe(?:ynolds)?\b[^=]*=\s*([0-9.eE+\-]+)", norm, re.I)
    if m:
        try:
            meta["reynolds"] = float(m.group(1))
        except ValueError:
            pass
    m = re.search(r"(?<!Top )(?<!Bot )Mach(?:\s*(?:number|Number))?[^=]*=\s*([0-9.eE+\-]+)", norm)
    if m:
        try:
            meta["mach"] = float(m.group(1))
        except ValueError:
            pass
    m = re.search(r"Ncrit\s*=\s*([0-9.eE+\-]+)", norm, re.I)
    if m:
        try:
            meta["ncrit"] = float(m.group(1))
        except ValueError:
            pass
    m = re.search(r"Polar\s+type\s*=\s*(\d+)", norm, re.I)
    if m:
        meta["polar_type"] = int(m.group(1))
    m = re.search(r"\btype\s*=\s*(\d+)\b", norm, re.I)
    if m and "polar_type" not in meta:
        meta["polar_type"] = int(m.group(1))


def parse_pol_text(
    text: str,
    *,
    default_name: str = "Imported polar",
    default_reynolds: float | None = None,
) -> list[Polar]:
    """Parse standard XFoil ``.pol`` text into one or more :class:`Polar` blocks.

    Handles the XFoil headers (``Calculated polar for:``, ``Reynolds number
    fixed =``, ``Mach =``, ``Ncrit =``, including Fortran ``0.100 e 6`` style
    numbers) and the 7-column data table ``alpha CL CD CDp Cm Top_Xtr Bot_Xtr``.
    Lines with fewer columns are accepted (missing optional columns -> ``None``).
    """
    blocks: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def new_block() -> dict[str, Any]:
        data: dict[str, Any] = {"meta": {}, "points": []}
        blocks.append(data)
        return data

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        # New polar block header.
        if re.search(r"Calculated\s+polar\s+for\s*:", line, re.I):
            current = new_block()
            _parse_header_fragment(line, current["meta"])
            continue
        if re.search(r"^\s*Airfoil\s*:", line, re.I):
            if current is None or current["points"]:
                current = new_block()
            _parse_header_fragment(line, current["meta"])
            continue
        values = _try_floats(line)
        if values is not None and len(values) >= 3:
            # Data row: alpha, CL, CD, [CDp, Cm, Top_Xtr, Bot_Xtr ...]
            if not all(math.isfinite(v) for v in values[:3]):
                continue
            if current is None:
                current = new_block()
            a, cl, cd = values[0], values[1], values[2]
            opt = list(values[3:]) + [None] * 4
            point = PolarPoint(
                alpha=float(a),
                cl=float(cl),
                cd=float(cd),
                cdp=float(opt[0]) if opt[0] is not None and math.isfinite(opt[0]) else None,
                cm=float(opt[1]) if opt[1] is not None and math.isfinite(opt[1]) else None,
                top_xtr=float(opt[2]) if opt[2] is not None and math.isfinite(opt[2]) else None,
                bot_xtr=float(opt[3]) if opt[3] is not None and math.isfinite(opt[3]) else None,
            )
            current["points"].append(point)
            continue
        # Header line (possibly containing key=value metadata).
        if current is not None:
            _parse_header_fragment(line, current["meta"])

    polars: list[Polar] = []
    for block in blocks:
        pts: list[PolarPoint] = block["points"]
        if not pts:
            continue
        meta = block["meta"]
        name = str(meta.get("name") or default_name).strip() or default_name
        re_val = meta.get("reynolds", default_reynolds)
        polar = Polar(
            name=name,
            source="imported",
            polar_type=int(meta.get("polar_type", 1)),
            reynolds=float(re_val) if re_val is not None else 0.0,
            mach=float(meta.get("mach", 0.0)),
            ncrit=float(meta.get("ncrit", 9.0)),
            points=pts,
            is_custom=True,
        )
        polars.append(polar)
    if not polars:
        raise ValueError("No polar data points found in the .pol text.")
    return polars


def parse_pol_file(path: str | Path, default_name: str | None = None) -> list[Polar]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Polar file not found: {p}")
    data = p.read_bytes()
    text = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = data.decode("latin-1", errors="replace")
    return parse_pol_text(text, default_name=default_name or p.stem)


def format_pol(polar: Polar) -> str:
    """Format one polar as a standard XFoil-style ``.pol`` text block."""
    name = " ".join(str(polar.name).split()) or "Unnamed polar"
    lines = [
        "",
        "   XFoil / Foilcraft polar export",
        f" Calculated polar for: {name}",
        f" Polar type = {int(polar.polar_type)}",
        f" Mach = {polar.mach:8.4f}     Re = {polar.reynolds:12.1f}     Ncrit = {polar.ncrit:7.3f}",
        "",
        "  alpha     CL        CD       CDp       CM    Top_Xtr Bot_Xtr",
        " ------- -------- --------- --------- -------- ------- -------",
    ]
    for p in sorted(polar.points, key=lambda q: q.alpha):
        cl = p.cl if p.cl is not None else 0.0
        cd = p.cd if p.cd is not None else 0.0
        cdp = p.cdp if p.cdp is not None else 0.0
        cm = p.cm if p.cm is not None else 0.0
        top = p.top_xtr if p.top_xtr is not None else 1.0
        bot = p.bot_xtr if p.bot_xtr is not None else 1.0
        lines.append(
            f" {p.alpha:7.3f} {cl:8.5f} {cd:9.6f} {cdp:9.6f} {cm:8.5f} {top:7.4f} {bot:7.4f}"
        )
    return "\n".join(lines) + "\n"


def export_polars_pol(path: str | Path, polars: Sequence[Polar]) -> Path:
    """Export one or more polars to a single ``.pol`` file (one block per polar)."""
    if not polars:
        raise ValueError("no polars selected for export")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(format_pol(pl).strip("\n") for pl in polars) + "\n", encoding="utf-8")
    return p


def export_polars_csv(path: str | Path, polars: Sequence[Polar]) -> Path:
    """Export polar points to CSV with airfoil/polar metadata columns."""
    if not polars:
        raise ValueError("no polars selected for export")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "airfoil_id", "polar_id", "polar_name", "airfoil_name", "source", "polar_type",
        "reynolds", "mach", "ncrit", "alpha", "cl", "cd", "cdp", "cm", "top_xtr", "bot_xtr",
    ]
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for polar in polars:
            for pt in sorted(polar.points, key=lambda q: q.alpha):
                writer.writerow([
                    polar.airfoil_id if polar.airfoil_id is not None else "",
                    polar.id if polar.id is not None else "",
                    polar.name,
                    polar.airfoil_name or "",
                    polar.source,
                    polar.polar_type,
                    f"{polar.reynolds:.1f}",
                    f"{polar.mach:.4f}",
                    f"{polar.ncrit:.3f}",
                    f"{pt.alpha:.3f}",
                    "" if pt.cl is None else f"{pt.cl:.6f}",
                    "" if pt.cd is None else f"{pt.cd:.6f}",
                    "" if pt.cdp is None else f"{pt.cdp:.6f}",
                    "" if pt.cm is None else f"{pt.cm:.6f}",
                    "" if pt.top_xtr is None else f"{pt.top_xtr:.5f}",
                    "" if pt.bot_xtr is None else f"{pt.bot_xtr:.5f}",
                ])
    return p


# --------------------------------------------------------------------------- #
# Aerodynamic calculations
# --------------------------------------------------------------------------- #
def _sorted_points(polar: Polar) -> list[PolarPoint]:
    return sorted((p for p in polar.points if p.cl is not None), key=lambda p: p.alpha)


def glide_ratio_points(polar: Polar) -> list[tuple[float, float]]:
    """Return ``(alpha, CL/CD)`` pairs where CD > 0."""
    out: list[tuple[float, float]] = []
    for p in sorted(polar.points, key=lambda q: q.alpha):
        if p.cl is None or p.cd is None or p.cd <= 1e-12:
            continue
        out.append((float(p.alpha), float(p.cl / p.cd)))
    return out


def interpolate_cl(polar: Polar, alpha: float) -> float | None:
    """Linearly interpolate CL at ``alpha`` (degrees); ``None`` outside the polar range."""
    pts = [p for p in sorted(polar.points, key=lambda q: q.alpha) if p.cl is not None]
    if not pts:
        return None
    if alpha < pts[0].alpha - 1e-9 or alpha > pts[-1].alpha + 1e-9:
        return None
    for a, b in zip(pts, pts[1:]):
        if a.alpha <= alpha <= b.alpha:
            if abs(b.alpha - a.alpha) < 1e-12:
                return float(a.cl)
            t = (alpha - a.alpha) / (b.alpha - a.alpha)
            return float(a.cl + t * (b.cl - a.cl))  # type: ignore[operator]
    # Single-point or exact endpoint.
    return float(pts[0].cl if abs(alpha - pts[0].alpha) < 1e-9 else pts[-1].cl)  # type: ignore[arg-type]


def interpolate_point(polar: Polar, alpha: float) -> PolarPoint | None:
    """Linearly interpolate all polar point values at ``alpha`` (None if outside the data)."""
    pts = sorted(
        (p for p in polar.points if p.cl is not None and p.cd is not None),
        key=lambda p: p.alpha,
    )
    if not pts:
        return None
    if alpha < pts[0].alpha - 1e-9 or alpha > pts[-1].alpha + 1e-9:
        return None
    # Exact match (within a tiny tolerance) -> return the nearest stored point.
    nearest = min(pts, key=lambda p: abs(p.alpha - alpha))
    if abs(nearest.alpha - alpha) <= 1e-9:
        return PolarPoint(nearest.alpha, nearest.cl, nearest.cd, nearest.cdp, nearest.cm, nearest.top_xtr, nearest.bot_xtr)
    for a, b in zip(pts, pts[1:]):
        if a.alpha <= alpha <= b.alpha:
            if abs(b.alpha - a.alpha) < 1e-12:
                return PolarPoint(float(alpha), a.cl, a.cd, a.cdp, a.cm, a.top_xtr, a.bot_xtr)
            t = (alpha - a.alpha) / (b.alpha - a.alpha)

            def _lerp(va, vb):
                if va is None or vb is None:
                    return None
                return float(va + t * (vb - va))

            return PolarPoint(
                alpha=float(alpha),
                cl=_lerp(a.cl, b.cl),
                cd=_lerp(a.cd, b.cd),
                cdp=_lerp(a.cdp, b.cdp),
                cm=_lerp(a.cm, b.cm),
                top_xtr=_lerp(a.top_xtr, b.top_xtr),
                bot_xtr=_lerp(a.bot_xtr, b.bot_xtr),
            )
    return None


def _zero_crossing_alpha(polar: Polar) -> float | None:
    pts = _sorted_points(polar)
    for a, b in zip(pts, pts[1:]):
        if a.cl is None or b.cl is None:
            continue
        if a.cl == 0.0:
            return float(a.alpha)
        if (a.cl < 0.0 < b.cl) or (a.cl > 0.0 > b.cl):
            t = (0.0 - a.cl) / (b.cl - a.cl)
            return float(a.alpha + t * (b.alpha - a.alpha))
    if pts and pts[-1].cl == 0.0:
        return float(pts[-1].alpha)
    return None


def polar_metrics(polar: Polar) -> dict[str, float | None]:
    """Compute common aerodynamic summary metrics for a polar."""
    pts = _sorted_points(polar)
    if not pts:
        return {
            "max_cl": None, "alpha_at_max_cl": None, "min_cd": None, "alpha_at_min_cd": None,
            "max_ld": None, "alpha_at_max_ld": None, "zero_lift_alpha": None, "cl_at_alpha0": None,
        }
    best_cl = max(pts, key=lambda p: p.cl)  # type: ignore[arg-type,return-value]
    cd_pts = [p for p in pts if p.cd is not None]
    best_cd = min(cd_pts, key=lambda p: p.cd) if cd_pts else None  # type: ignore[arg-type,return-value]
    ld_pts = [(p, p.cl / p.cd) for p in pts if p.cd is not None and p.cd > 1e-12]
    best_ld = max(ld_pts, key=lambda t: t[1]) if ld_pts else None
    return {
        "max_cl": float(best_cl.cl),
        "alpha_at_max_cl": float(best_cl.alpha),
        "min_cd": float(best_cd.cd) if best_cd is not None and best_cd.cd is not None else None,
        "alpha_at_min_cd": float(best_cd.alpha) if best_cd is not None else None,
        "max_ld": float(best_ld[1]) if best_ld is not None else None,
        "alpha_at_max_ld": float(best_ld[0].alpha) if best_ld is not None else None,
        "zero_lift_alpha": _zero_crossing_alpha(polar),
        "cl_at_alpha0": interpolate_cl(polar, 0.0),
    }


def polar_label(polar: Polar) -> str:
    """Compact label used in legends/tables."""
    base = polar.airfoil_name or polar.name
    re_part = f"Re {polar.reynolds:,.0f}" if polar.reynolds else "Re n/a"
    suffix = ""
    if polar.source != "legacy":
        suffix = f" · {polar.source}"
    return f"{base} · {re_part} · Type {polar.polar_type}{suffix}"


# --------------------------------------------------------------------------- #
# Pressure coefficient (Cp) parsing
# --------------------------------------------------------------------------- #
def parse_cp_text(text: str) -> CpDistribution:
    """Parse an XFoil ``CPWR`` file (pairs ``x Cp`` around the contour)."""
    pts: list[tuple[float, float]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        vals = _try_floats(line)
        if vals is None or len(vals) < 2:
            continue
        x, cp = float(vals[0]), float(vals[1])
        if math.isfinite(x) and math.isfinite(cp):
            pts.append((x, cp))
    if len(pts) < 5:
        raise ValueError("No valid Cp data found.")
    xs = [p[0] for p in pts]
    i_le = min(range(len(pts)), key=lambda i: xs[i])
    # XFoil writes TE(upper) -> LE -> TE(lower).
    upper = pts[: i_le + 1]
    lower = pts[i_le:]
    upper_sorted = sorted(upper, key=lambda p: p[0])
    lower_sorted = sorted(lower, key=lambda p: p[0])
    return CpDistribution(contour=pts, upper=upper_sorted, lower=lower_sorted)


# --------------------------------------------------------------------------- #
# XFoil batch runner
# --------------------------------------------------------------------------- #
class XfoilError(RuntimeError):
    """Raised when XFoil fails or produces no usable output."""


class XfoilTimeoutError(XfoilError):
    """Raised when the XFoil subprocess exceeds its timeout."""


@dataclass
class XfoilPolarResult:
    polar: Polar
    stdout: str
    stderr: str
    returncode: int | None
    elapsed_s: float
    timed_out: bool = False
    airfoil_file: str = ""
    polar_file: str = ""


@dataclass
class XfoilCpResult:
    alpha_deg: float
    reynolds: float
    mach: float
    ncrit: float
    distribution: CpDistribution
    cl: float | None = None
    cd: float | None = None
    cm: float | None = None
    stdout: str = ""
    stderr: str = ""
    elapsed_s: float = 0.0


def _validate_alpha_range(alpha_start: float, alpha_end: float, alpha_step: float) -> tuple[float, float, float]:
    a0, a1, da = float(alpha_start), float(alpha_end), float(alpha_step)
    if not (math.isfinite(a0) and math.isfinite(a1) and math.isfinite(da)):
        raise ValueError("alpha start/end/step must be finite")
    if da <= 0.0:
        raise ValueError("alpha step must be > 0")
    if a1 < a0:
        raise ValueError("alpha_end must be >= alpha_start")
    count = int(math.floor((a1 - a0) / da + 1e-9)) + 1
    if count > 600:
        raise ValueError("alpha range produces too many points (>600)")
    return a0, a1, da


def _validate_flow(reynolds: float, mach: float, ncrit: float, iterations: int) -> None:
    if not math.isfinite(reynolds) or reynolds < 100.0:
        raise ValueError("Reynolds number must be >= 100")
    if not math.isfinite(mach) or not (0.0 <= mach <= 0.99):
        raise ValueError("Mach number must be within [0, 0.99]")
    if not math.isfinite(ncrit) or not (0.0 <= ncrit <= 30.0):
        raise ValueError("Ncrit must be within [0, 30]")
    if int(iterations) < 1:
        raise ValueError("iterations must be >= 1")


def build_xfoil_polar_script(
    airfoil_filename: str,
    *,
    reynolds: float,
    mach: float = 0.0,
    ncrit: float = 9.0,
    alpha_start: float = -8.0,
    alpha_end: float = 13.0,
    alpha_step: float = 0.5,
    iterations: int = 50,
    polar_filename: str = "polar.pol",
    vacc: float | None = None,
    xtr_top: float | None = None,
    xtr_bottom: float | None = None,
) -> str:
    """Build the stdin batch script for XFoil 6.94 (verified against Xfoil.exe)."""
    a0, a1, da = _validate_alpha_range(alpha_start, alpha_end, alpha_step)
    _validate_flow(reynolds, mach, ncrit, iterations)
    for name, val in (("xtr_top", xtr_top), ("xtr_bottom", xtr_bottom)):
        if val is not None and (not math.isfinite(float(val)) or not (0.0 < float(val) <= 1.0)):
            raise ValueError(f"{name} must be within (0, 1] (fraction of chord)")
    lines = [
        "LOAD",
        str(airfoil_filename),
        "PANE",
        "OPER",
        f"VISC {float(reynolds):g}",
        f"MACH {float(mach):g}",
        "VPAR",
        "N",
        f"{float(ncrit):g}",
    ]
    if xtr_top is not None or xtr_bottom is not None:
        # Forced boundary-layer trip positions (fraction of chord, 1.0 = free transition).
        lines += [
            "XTR",
            f"{float(xtr_top if xtr_top is not None else 1.0):g}",
            f"{float(xtr_bottom if xtr_bottom is not None else 1.0):g}",
        ]
    lines += [
        "",
        "ITER",
        f"{int(iterations)}",
    ]
    if vacc is not None and math.isfinite(vacc):
        lines.append(f"VACC {float(vacc):g}")
    lines += [
        "PACC",
        str(polar_filename),
        "",
        f"ASEQ {a0:g} {a1:g} {da:g}",
        "PACC",
        "",
        "QUIT",
    ]
    return "\n".join(lines) + "\n"


def build_xfoil_cp_script(
    airfoil_filename: str,
    *,
    alpha_deg: float,
    reynolds: float,
    mach: float = 0.0,
    ncrit: float = 9.0,
    iterations: int = 50,
    cp_filename: str = "cp.txt",
) -> str:
    if not math.isfinite(alpha_deg):
        raise ValueError("alpha must be finite")
    _validate_flow(reynolds, mach, ncrit, iterations)
    lines = [
        "LOAD",
        str(airfoil_filename),
        "PANE",
        "OPER",
        f"VISC {float(reynolds):g}",
        f"MACH {float(mach):g}",
        "VPAR",
        "N",
        f"{float(ncrit):g}",
        "",
        "ITER",
        f"{int(iterations)}",
        f"ALFA {float(alpha_deg):g}",
        "CPWR",
        str(cp_filename),
        "",
        "QUIT",
    ]
    return "\n".join(lines) + "\n"


def run_command_with_timeout(
    cmd: Sequence[str],
    *,
    input_text: str,
    cwd: Path,
    timeout: float,
    hide_window: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a command with stdin text and a hard timeout (Windows no-console flag)."""
    kwargs: dict[str, Any] = {
        "input": input_text,
        "cwd": str(cwd),
        "text": True,
        "capture_output": True,
        "timeout": float(timeout),
    }
    if os.name == "nt" and hide_window:
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(list(cmd), **kwargs)


def _find_airfoil_name(airfoil_name: str | None, parsed: list[Polar], coords_name: str) -> str:
    if airfoil_name:
        return airfoil_name
    if parsed and parsed[0].name:
        return parsed[0].name
    return coords_name


def run_xfoil_polar(
    xfoil_exe: str | Path,
    coords: Any,
    *,
    reynolds: float,
    mach: float = 0.0,
    ncrit: float = 9.0,
    alpha_start: float = -8.0,
    alpha_end: float = 13.0,
    alpha_step: float = 0.5,
    polar_type: int = 1,
    iterations: int = 50,
    timeout_s: float = 60.0,
    airfoil_name: str = "Airfoil",
    workdir: str | Path | None = None,
    vacc: float | None = None,
    xtr_top: float | None = None,
    xtr_bottom: float | None = None,
) -> XfoilPolarResult:
    """Run ``Xfoil.exe`` in a temporary directory and return the computed polar."""
    from src.airfoil_io import export_selig_dat

    exe = Path(xfoil_exe)
    if not exe.exists():
        raise FileNotFoundError(f"XFoil executable not found: {exe}")
    a0, a1, da = _validate_alpha_range(alpha_start, alpha_end, alpha_step)
    _validate_flow(reynolds, mach, ncrit, iterations)
    if int(polar_type) not in (1, 2, 3):
        raise ValueError("polar_type must be 1, 2 or 3")

    owned_tmp = workdir is None
    tmp = Path(tempfile.mkdtemp(prefix="foilcraft_xfoil_")) if owned_tmp else Path(workdir)
    tmp.mkdir(parents=True, exist_ok=True)
    airfoil_file = tmp / "airfoil.dat"
    polar_file = tmp / "polar.pol"
    try:
        points = coords.selig if hasattr(coords, "selig") else coords
        export_selig_dat(airfoil_file, airfoil_name or "Airfoil", points)
        script = build_xfoil_polar_script(
            airfoil_file.name,
            reynolds=reynolds, mach=mach, ncrit=ncrit,
            alpha_start=a0, alpha_end=a1, alpha_step=da,
            iterations=iterations, polar_filename=polar_file.name, vacc=vacc,
            xtr_top=xtr_top, xtr_bottom=xtr_bottom,
        )
        t0 = time.perf_counter()
        try:
            proc = run_command_with_timeout([str(exe)], input_text=script, cwd=tmp, timeout=float(timeout_s))
        except subprocess.TimeoutExpired as exc:
            elapsed = time.perf_counter() - t0
            out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            raise XfoilTimeoutError(
                f"XFoil timed out after {float(timeout_s):.1f} s (temporary directory cleaned)."
            ) from exc
        elapsed = time.perf_counter() - t0
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        if not polar_file.exists() or polar_file.stat().st_size == 0:
            tail = " | ".join(stdout.strip().splitlines()[-4:])
            raise XfoilError(f"XFoil produced no polar file (exit code {proc.returncode}). {tail}")
        try:
            parsed = parse_pol_file(polar_file)
        except Exception as exc:  # noqa: BLE001
            raise XfoilError(f"Could not parse the XFoil polar output: {exc}") from exc
        polar = parsed[0]
        name = _find_airfoil_name(airfoil_name, parsed, airfoil_name)
        polar.name = f"{name} · Re {float(reynolds):,.0f} · Type {int(polar_type)}"
        polar.airfoil_name = name
        polar.source = "xfoil"
        polar.polar_type = int(polar_type)
        polar.reynolds = float(reynolds)
        polar.mach = float(mach)
        polar.ncrit = float(ncrit)
        polar.is_custom = True
        polar.created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return XfoilPolarResult(
            polar=polar, stdout=stdout, stderr=stderr, returncode=proc.returncode,
            elapsed_s=elapsed, timed_out=False, airfoil_file=airfoil_file.name,
            polar_file=polar_file.name,
        )
    finally:
        if owned_tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def run_xfoil_cp(
    xfoil_exe: str | Path,
    coords: Any,
    *,
    alpha_deg: float,
    reynolds: float,
    mach: float = 0.0,
    ncrit: float = 9.0,
    iterations: int = 50,
    timeout_s: float = 45.0,
    airfoil_name: str = "Airfoil",
    workdir: str | Path | None = None,
) -> XfoilCpResult:
    """Compute a Cp distribution with XFoil ``CPWR`` in a temporary directory."""
    from src.airfoil_io import export_selig_dat

    exe = Path(xfoil_exe)
    if not exe.exists():
        raise FileNotFoundError(f"XFoil executable not found: {exe}")
    _validate_flow(reynolds, mach, ncrit, iterations)
    owned_tmp = workdir is None
    tmp = Path(tempfile.mkdtemp(prefix="foilcraft_cp_")) if owned_tmp else Path(workdir)
    tmp.mkdir(parents=True, exist_ok=True)
    airfoil_file = tmp / "airfoil.dat"
    cp_file = tmp / "cp.txt"
    try:
        points = coords.selig if hasattr(coords, "selig") else coords
        export_selig_dat(airfoil_file, airfoil_name or "Airfoil", points)
        script = build_xfoil_cp_script(
            airfoil_file.name, alpha_deg=alpha_deg, reynolds=reynolds, mach=mach,
            ncrit=ncrit, iterations=iterations, cp_filename=cp_file.name,
        )
        t0 = time.perf_counter()
        try:
            proc = run_command_with_timeout([str(exe)], input_text=script, cwd=tmp, timeout=float(timeout_s))
        except subprocess.TimeoutExpired as exc:
            raise XfoilTimeoutError(f"XFoil Cp calculation timed out after {float(timeout_s):.1f} s.") from exc
        elapsed = time.perf_counter() - t0
        stdout = proc.stdout or ""
        if not cp_file.exists() or cp_file.stat().st_size == 0:
            raise XfoilError(f"XFoil produced no Cp file (exit code {proc.returncode}).")
        dist = parse_cp_text(cp_file.read_text(encoding="utf-8", errors="replace"))
        # Extract final CL / CD / Cm from XFoil stdout if available.
        cl = cd = cm = None
        matches = re.findall(r"CL\s*=\s*([0-9.+\-Ee]+)", stdout)
        if matches:
            try:
                cl = float(matches[-1])
            except ValueError:
                pass
        matches = re.findall(r"CD\s*=\s*([0-9.+\-Ee]+)", stdout)
        if matches:
            try:
                cd = float(matches[-1])
            except ValueError:
                pass
        matches = re.findall(r"Cm\s*=\s*([0-9.+\-Ee]+)", stdout)
        if matches:
            try:
                cm = float(matches[-1])
            except ValueError:
                pass
        return XfoilCpResult(
            alpha_deg=float(alpha_deg), reynolds=float(reynolds), mach=float(mach),
            ncrit=float(ncrit), distribution=dist, cl=cl, cd=cd, cm=cm,
            stdout=stdout, stderr=proc.stderr or "", elapsed_s=elapsed,
        )
    finally:
        if owned_tmp:
            shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- #
# XFoil settings (JSON persisted; matches the classic XFoil settings dialog)
# --------------------------------------------------------------------------- #
@dataclass
class XfoilSettings:
    hide_xfoil: bool = True
    hide_output: bool = True
    processing_type: int = 1
    iterations: int = 10
    alpha_step: float = 0.10
    max_alpha_range: float = 36.0
    filt_enabled: bool = True
    filt_value: float = 1.0
    ncrit: float = 9.0
    mach: float = 0.0
    vacc: float = 0.01
    ppar_enabled: bool = True
    ppar_n: int = 80
    recompute_data: bool = False
    timeout_s: float = 60.0
    max_startup_s: float = 6.0
    max_coord_s: float = 5.0
    confirm_on_timeout: bool = True


def default_xfoil_settings() -> XfoilSettings:
    return XfoilSettings()


def xfoil_settings_to_dict(settings: XfoilSettings) -> dict[str, Any]:
    return asdict(settings)


def _f(value: Any, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float(default)
    return v if math.isfinite(v) else float(default)


def _i(value: Any, default: int) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return int(default)


def _b(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(default)


def xfoil_settings_from_dict(data: Mapping[str, Any] | None) -> XfoilSettings:
    d = default_xfoil_settings()
    if not isinstance(data, Mapping):
        return d
    s = XfoilSettings()
    s.hide_xfoil = _b(data.get("hide_xfoil"), d.hide_xfoil)
    s.hide_output = _b(data.get("hide_output"), d.hide_output)
    s.processing_type = int(min(max(_i(data.get("processing_type"), d.processing_type), 1), 3))
    s.iterations = int(min(max(_i(data.get("iterations"), d.iterations), 1), 2000))
    s.alpha_step = min(max(_f(data.get("alpha_step"), d.alpha_step), 0.01), 5.0)
    s.max_alpha_range = min(max(_f(data.get("max_alpha_range"), d.max_alpha_range), 1.0), 90.0)
    s.filt_enabled = _b(data.get("filt_enabled"), d.filt_enabled)
    s.filt_value = min(max(_f(data.get("filt_value"), d.filt_value), 0.0), 10.0)
    s.ncrit = min(max(_f(data.get("ncrit"), d.ncrit), 0.0), 30.0)
    s.mach = min(max(_f(data.get("mach"), d.mach), 0.0), 0.99)
    s.vacc = min(max(_f(data.get("vacc"), d.vacc), 0.0), 1.0)
    s.ppar_enabled = _b(data.get("ppar_enabled"), d.ppar_enabled)
    s.ppar_n = int(min(max(_i(data.get("ppar_n"), d.ppar_n), 20), 400))
    s.recompute_data = _b(data.get("recompute_data"), d.recompute_data)
    s.timeout_s = min(max(_f(data.get("timeout_s"), d.timeout_s), 1.0), 600.0)
    s.max_startup_s = min(max(_f(data.get("max_startup_s"), d.max_startup_s), 1.0), 120.0)
    s.max_coord_s = min(max(_f(data.get("max_coord_s"), d.max_coord_s), 1.0), 120.0)
    s.confirm_on_timeout = _b(data.get("confirm_on_timeout"), d.confirm_on_timeout)
    return s


def save_xfoil_settings(path: str | Path, settings: XfoilSettings) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(xfoil_settings_to_dict(settings), indent=2), encoding="utf-8")
    return p


def load_xfoil_settings(path: str | Path) -> XfoilSettings:
    p = Path(path)
    if not p.exists():
        return default_xfoil_settings()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default_xfoil_settings()
    return xfoil_settings_from_dict(data if isinstance(data, Mapping) else None)
