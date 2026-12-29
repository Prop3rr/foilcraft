# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Foilcraft (ONEDIR, windowed, start-fast).

Builds ``dist/Foilcraft/Foilcraft.exe`` plus its ``_internal`` folder.  Unlike
the earlier one-file build, Windows does not unpack DLLs to %TEMP% on every
launch, so startup is much faster.  The Inno Setup script (``installer.iss``)
compresses the whole folder into a single ``Foilcraft_Setup.exe`` installer.

Bundled content:
* all Python modules (no SciPy, no matplotlib, no OpenCV, no pandas),
* the SQLite airfoil/polar database and sample .dat files under ``data/``,
* the legacy ``Xfoil.exe`` binary in the application directory.

``src/resources.py`` resolves bundled files through ``sys._MEIPASS`` (the
``_internal`` folder in PyInstaller 6 onedir builds) and keeps writable user
data in ``%LOCALAPPDATA%/Foilcraft/data`` so custom airfoils, polars, XFoil
settings and exports persist between runs.
"""

import os
from pathlib import Path

ROOT = Path(SPECPATH).resolve()

datas = [
    (str(ROOT / "data" / "airfoils.db"), "data"),
]
_samples = ROOT / "data" / "samples"
if _samples.is_dir():
    datas.append((str(_samples), "data/samples"))

# Branding assets (window icon, splash/About artwork, installer images).
_branding = ROOT / "assets" / "branding"
# Explicit absolute path so PyInstaller never fails silently on a relative icon.
ICON_PATH = os.path.abspath(os.path.join(str(ROOT), "assets", "branding", "foilcraft.ico"))
if _branding.is_dir():
    datas.append((os.path.abspath(str(_branding)), "assets/branding"))

binaries = []
_xfoil = ROOT / "bin" / "Xfoil.exe"
if _xfoil.exists():
    binaries.append((str(_xfoil), "."))

hiddenimports = [
    "src.polars",
    "src.polar_dialog",
    "src.resources",
    "src.rib_geometry",
    "src.rib_designer",
    "utils.math_utils",
    "PIL.Image",
    "PIL.BmpImagePlugin",
    "PIL.GifImagePlugin",
    "PIL.TiffImagePlugin",
    "PIL.JpegImagePlugin",
    "PIL.PngImagePlugin",
]

a = Analysis(
    [str(ROOT / "src" / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "scipy", "matplotlib", "tkinter", "pandas", "pytz", "cv2",
        "PyQt5", "PyQt6", "PySide2", "IPython", "pytest",
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
        "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DInput",
        "PySide6.Qt3DLogic", "PySide6.Qt3DExtras", "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets", "PySide6.QtQml", "PySide6.QtQuick",
        "PySide6.QtQuickWidgets", "PySide6.QtQuickControls2",
        "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtNetwork",
        "PySide6.QtSql", "PySide6.QtCharts", "PySide6.QtDataVisualization",
    ],
    noarchive=False,
    optimize=0,
)

# --------------------------------------------------------------------------- #
# Trim unused Qt binaries/plugins/translations collected by the PySide6 hook.
# Everything imported at runtime is kept (QtCore, QtGui, QtWidgets, QtSvg,
# QtTest, QtOpenGL, QtOpenGLWidgets, imageformats and platform plugins).
# --------------------------------------------------------------------------- #
_UNUSED_QT_DLLS = {
    "opengl32sw.dll",        # software OpenGL fallback
    "qt6quick.dll",          # QML/Quick stack
    "qt6quickwidgets.dll",
    "qt6quickcontrols2.dll",
    "qt6qml.dll",
    "qt6qmlmodels.dll",
    "qt6qmlmeta.dll",
    "qt6qmlworkerscript.dll",
    "qt6pdf.dll",            # QtPdf / QtPrintSupport (PDF export uses QtGui QPdfWriter)
    "qt6network.dll",        # QtNetwork + TLS plugins
    "qt6virtualkeyboard.dll",
    "qt6multimedia.dll",
    "qt63dcore.dll",
    "qt63drender.dll",
}


def _keep_qt(entry):
    dest = str(entry[0]).replace("\\", "/")
    base = dest.rsplit("/", 1)[-1].lower()
    if base in _UNUSED_QT_DLLS:
        return False
    if dest.startswith("PySide6/translations/"):
        return False
    if dest.startswith("PySide6/plugins/tls/") or dest.startswith("PySide6/plugins/networkinformation/"):
        return False
    if dest.startswith("PySide6/plugins/platforminputcontexts/") and "qtvirtualkeyboard" in base:
        return False
    return True


a.binaries = [entry for entry in a.binaries if _keep_qt(entry)]
a.datas = [entry for entry in a.datas if _keep_qt(entry)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Foilcraft",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON_PATH if os.path.exists(ICON_PATH) else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Foilcraft",
)
