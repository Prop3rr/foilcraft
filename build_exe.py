#!/usr/bin/env python3
"""Build and verify the standalone Foilcraft Windows application (--onedir).

Uses PyInstaller with ``Foilcraft.spec`` (``--onedir --windowed --name Foilcraft``).
The result is ``dist/Foilcraft/Foilcraft.exe`` plus its ``_internal`` folder.
Unlike the previous one-file build, nothing is extracted to %TEMP% on launch,
so startup is fast.  The optional Inno Setup script (``installer.iss``) packs
the folder into the single compressed ``dist/Foilcraft_Setup.exe`` installer.

After building, the exe is launched with the hidden ``--smoke-test`` flag, which
opens the real main window, loads the bundled database, verifies Xfoil.exe is
reachable, writes a small JSON report, and exits cleanly.

If ``dist/Foilcraft/Foilcraft.exe`` is currently in use (Foilcraft.exe is
running), the build is written to ``dist_staging/Foilcraft`` instead so the
running application is never disturbed.

Usage:
    python build_exe.py                # clean build + smoke verification
    python build_exe.py --skip-verify
    python build_exe.py --skip-build   # only re-run the exe verification
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "Foilcraft.spec"
APP_NAME = "Foilcraft"


def log(msg: str = "") -> None:
    print(msg, flush=True)


def _foilcraft_running() -> bool:
    """True if a Foilcraft.exe process is currently running (Windows)."""
    if os.name != "nt":
        return False
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {APP_NAME}.exe", "/NH"],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        return f"{APP_NAME}.exe" in out
    except Exception:  # noqa: BLE001
        return False


def dist_paths(dist_root: Path) -> tuple[Path, Path]:
    """Return ``(dist_dir, exe_path)`` for the onedir build."""
    dist_dir = dist_root / APP_NAME
    return dist_dir, dist_dir / f"{APP_NAME}.exe"


def preflight(dist_root: Path, primary_dist_root: Path) -> None:
    log("=" * 78)
    log("PREFLIGHT")
    log("=" * 78)
    try:
        import PyInstaller  # noqa: F401

        log(f"PyInstaller: {PyInstaller.__version__}")
    except ImportError as exc:  # noqa: BLE001
        raise SystemExit("PyInstaller is not installed. Run: python -m pip install pyinstaller") from exc
    if not SPEC.exists():
        raise SystemExit(f"Missing PyInstaller spec: {SPEC}")
    db = ROOT / "data" / "airfoils.db"
    if not db.exists():
        raise SystemExit(f"Missing database: {db} (restore data/airfoils.db from the repository)")
    log(f"Database bundled: {db} ({db.stat().st_size / 1e6:.1f} MB)")
    xfoil = ROOT / "bin" / "Xfoil.exe"
    if not xfoil.exists():
        log(f"WARNING: Xfoil.exe not found at {xfoil}; the exe will build without XFoil support.")
    else:
        log(f"XFoil bundled: {xfoil} ({xfoil.stat().st_size / 1e6:.2f} MB)")
    log(f"Spec: {SPEC}")
    if dist_root != primary_dist_root:
        primary_exe = primary_dist_root / APP_NAME / f"{APP_NAME}.exe"
        log(f"NOTE: {primary_exe} is in use by a running {APP_NAME}.exe.")
        log(f"      Building safely to {dist_root / APP_NAME} instead (your running app is untouched).")


def build(clean: bool, dist_root: Path) -> tuple[Path, Path]:
    dist_dir, exe_path = dist_paths(dist_root)
    log("")
    log("=" * 78)
    log(f"PYINSTALLER BUILD (--onedir --windowed --name {APP_NAME})")
    log("=" * 78)
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm"]
    if clean:
        cmd.append("--clean")
    cmd += ["--distpath", str(dist_root), "--workpath", str(ROOT / "build"), str(SPEC)]
    log(" ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise SystemExit(f"PyInstaller build failed with exit code {proc.returncode}")
    if not exe_path.exists():
        raise SystemExit(f"Build finished but executable was not created: {exe_path}")
    exe_mb = exe_path.stat().st_size / 1e6
    folder_mb = sum(f.stat().st_size for f in exe_path.parent.rglob("*") if f.is_file()) / 1e6
    log(f"Build finished in {time.time() - t0:.1f}s")
    log(f"Executable: {exe_path} ({exe_mb:.2f} MB)")
    log(f"Onedir folder: {exe_path.parent} ({folder_mb:.1f} MB uncompressed)")
    return exe_path.parent, exe_path


def verify(dist_dir: Path, exe_path: Path) -> dict:
    log("")
    log("=" * 78)
    log("EXE LAUNCH VERIFICATION (--smoke-test)")
    log("=" * 78)
    if not exe_path.exists():
        raise SystemExit(f"Executable missing: {exe_path}")
    report_path = Path(tempfile.gettempdir()) / f"foilcraft_smoke_report_{os.getpid()}.json"
    if report_path.exists():
        report_path.unlink()
    env = os.environ.copy()
    env.pop("QT_QPA_PLATFORM", None)  # use the native Windows platform plugin
    cmd = [str(exe_path), "--smoke-test", "--smoke-report", str(report_path), "--smoke-delay-ms", "1500"]
    log("Launching: " + " ".join(cmd))
    t0 = time.time()
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        proc = subprocess.run(cmd, cwd=str(dist_dir), env=env, timeout=180, creationflags=creationflags)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit("The built exe did not exit within 180 s during --smoke-test") from exc
    elapsed = time.time() - t0
    log(f"Exe exit code: {proc.returncode} (elapsed {elapsed:.1f}s)")
    if proc.returncode != 0:
        raise SystemExit(f"The built exe exited with code {proc.returncode}")
    if not report_path.exists():
        raise SystemExit(f"Smoke report was not written: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    log("Smoke report:")
    for k, v in report.items():
        log(f"  {k}: {v}")
    problems = []
    if not report.get("frozen"):
        problems.append("process is not frozen")
    if int(report.get("airfoils") or 0) < 2202:
        problems.append(f"expected >=2202 airfoils, got {report.get('airfoils')}")
    if int(report.get("polars") or 0) < 1:
        problems.append(f"legacy polars not found in bundled DB: {report.get('polars')}")
    if not report.get("xfoil_found"):
        problems.append("bundled Xfoil.exe not resolved")
    if not report.get("preview_ok"):
        problems.append("main window did not select/preview an airfoil")
    try:
        report_path.unlink()
    except OSError:
        pass
    if problems:
        raise SystemExit("Exe verification failed: " + "; ".join(problems))
    log("")
    log("VERIFICATION PASSED: the frozen executable launched cleanly, loaded the bundled")
    log("airfoil + polar database, found Xfoil.exe and rendered the main window preview.")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-build", action="store_true", help="Only run the exe launch verification")
    ap.add_argument("--skip-verify", action="store_true", help="Build only; do not launch the exe")
    ap.add_argument("--no-clean", action="store_true", help="Do not pass --clean to PyInstaller")
    args = ap.parse_args(argv)

    primary_root = ROOT / "dist"
    dist_root = ROOT / "dist_staging" if _foilcraft_running() else primary_root
    dist_dir, exe_path = dist_paths(dist_root)

    if not args.skip_build:
        preflight(dist_root, primary_root)
        dist_dir, exe_path = build(clean=not args.no_clean, dist_root=dist_root)
    if not args.skip_verify:
        verify(dist_dir, exe_path)
    else:
        log("Verification skipped; executable at " + str(exe_path))
    if dist_root != primary_root:
        log("")
        log("=" * 78)
        log(f"NOTE: A {APP_NAME}.exe window is currently running, so the fresh build was")
        log(f"written to: {exe_path}")
        log(f"Close the running app, then run `python build_exe.py` again to update dist/{APP_NAME},")
        log("or simply launch the staged exe above.")
        log("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
