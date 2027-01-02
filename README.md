# Foilcraft

![Foilcraft](assets/branding/splash_raw.png)

**Foilcraft** is a native Windows airfoil analysis and design suite built with Python, PySide6 (Qt 6) and pyqtgraph. It brings together airfoil database management, XFOIL polar analysis, interactive geometry and spline tools, raster-to-airfoil import, rib/template CAD and 1:1 printable PDF/DXF export in one desktop application.

## Download for Windows

**[Download Foilcraft_Setup.exe (latest release)](https://github.com/Prop3rr/foilcraft/releases/latest)**

The installer includes everything needed to run Foilcraft on 64-bit Windows 10/11:

- Python runtime, Qt 6 and all required libraries
- Airfoil and pre-computed polar database
- `Xfoil.exe` for XFOIL polar and Cp analysis
- Desktop and Start Menu shortcuts

No Python installation is required. The app keeps your custom airfoils, polars, settings and exports in `%LOCALAPPDATA%\Foilcraft\data`, so your library persists between runs and updates.

## Features

### Airfoil database and management
- Searchable, sortable database of **631 airfoils** and **12,500+ polars**
- Multi-column list with **Name, Max Thickness % and Max Camber %** and click-to-sort headers (numeric sorting for thickness/camber)
- Live grouped airfoil preview with thickness, camber, maximum-thickness/camber positions and trailing-edge gap readouts
- Multi-selection (Shift/Ctrl) with **Delete** key support and cascading removal of associated polars
- **F2 quick edit** for airfoil name and note in one dialog
- Create, clone, rename, delete, annotate and compare airfoils
- Parameter filtering and geometric similarity matching with resemblance percentage shown in the list
- Unified **Import Airfoil(s)...** (multi-file Selig `.dat`, Lednicer `.cor`, `.pro`, `.koo`, raster images) and **Export Airfoil...** (`.dat`, `.cor`, `.pro`, `.koo`, `.txt`) plus DXF outline export
- Custom airfoil and polar storage in a local SQLite database

### Geometry and process tools
- Parametric target modifications (thickness, camber, leading edge, trailing edge)
- Graphical draggable upper/lower surface and thickness/camber spline editors
- Shape modification dialog with live-preview sliders for thickness/camber scale and max-thickness/max-camber positions
- Repanelling, chord adjustment, trailing-edge gap control and panel-distribution smoothing
- Savitzky-Golay and cubic smoothing-spline filters with pure-NumPy math helpers
- Roughness analysis with curvature and |Δ²y| curves
- Six airfoil blending tools (linear, upper/lower, thickness/camber, front/rear, etc.)
- NACA 4-digit and 5-digit generators

### XFOIL polar analysis and charts
- Bundled **`Xfoil.exe`** runner with configurable iterations, Mach, Ncrit, VACC and timeout settings
- **Calculate New Polar** across multiple Reynolds numbers in one batch
- **Generate Missing Polars...** finds airfoils with zero saved polars and computes all 20 standard Reynolds numbers (30,000–500,000) for each in a cancellable background batch
- Optional post-import XFOIL polar generation for newly imported airfoils across all 20 Reynolds numbers from 30,000 to 500,000, with live airfoil/Reynolds progress and automatic database saving
- Polar viewer with interactive **pyqtgraph** charts: drag polar Cl(Cd), lift Cl(α), moment Cm(α) and glide ratio Cl/Cd(α)
- **Type 2**: different airfoils at the same Reynolds number
- **Type 3**: one airfoil across selected Reynolds numbers and alpha values
- **Type 4**: free-criteria advanced polars with turbulators and on-the-fly geometry modifications
- Pressure coefficient **Cp** distribution around the airfoil
- `.pol`/`.csv` import and export, polar deletion and detached/popped-out chart windows

### Raster airfoil import
- Convert bitmap/raster airfoil images (PNG, BMP, GIF, TIFF, JPEG) into smooth Selig coordinates
- Otsu thresholding and 8-connected silhouette isolation (pure NumPy, no OpenCV required)
- Optional coordinate adjustment during import

### Ribs, templates and CAD export
- Interactive rib and foam-cutting template designer with live preview
- Skin thickness, spars, lightening holes, leading/trailing-edge stock and building tabs
- **DXF export** for CAD/CAM (R12 and R2000+, layered geometry)
- **1:1 vector PDF export** using Qt `QPdfWriter` with exact millimetre scaling, spar notches, labels and alignment crosshairs
- **Automatic page orientation** (Portrait/Landscape) matching standard CAD layout: wide ribs are placed on Landscape pages when that fits better or requires fewer tiled pages
- Multi-page tiling on A4 or Letter paper for 1:1 printing

## Build from source

### Requirements
- Windows 10/11 (64-bit)
- Python 3.11+
- `pip install -r requirements.txt`
- Optional: Inno Setup 6 (`iscc`) to build the installer

### Build steps

```powershell
# from the repository root
python -m pip install -r requirements.txt

# generate branding assets (icon + installer bitmaps)
python scripts/prepare_branding.py

# run the test suite
python -m pytest -q

# build the fast onedir application and run its smoke test
python build_exe.py
# -> dist\Foilcraft\Foilcraft.exe (+ _internal folder)

# optional: build the compressed single-file installer
iscc installer.iss
# -> dist\Foilcraft_Setup.exe
```

You can also run the app directly from source:

```powershell
python src/main.py
```

The PyInstaller spec (`Foilcraft.spec`) bundles the database, `Xfoil.exe` and branding assets; `installer.iss` compresses the `dist\Foilcraft\` folder into `Foilcraft_Setup.exe` with LZMA2 compression and Desktop/Start Menu shortcuts.

## Project structure

```text
src/                 Application code (PySide6 UI, geometry, polars, rib CAD)
utils/               Pure-NumPy math helpers (PCHIP, Savitzky-Golay, smoothing spline, components)
scripts/             Branding asset preparation (prepare_branding.py)
bin/Xfoil.exe        Bundled XFOIL 6.94 executable used for polar/Cp analysis
tests/               pytest test suite
assets/branding/     App icon, splash artwork and Inno Setup bitmaps
data/airfoils.db     SQLite airfoil and polar database
data/samples/        Sample Selig airfoil files
Foilcraft.spec       PyInstaller onedir build configuration
build_exe.py         Build + launch verification helper
installer.iss        Inno Setup installer script
requirements.txt     Python dependencies
```

## Notes

- The bundled `Xfoil.exe` is Mark Drela's XFOIL 6.94 (GNU GPLv2).
- Foilcraft uses its own pure-NumPy implementations for splines, smoothing and connected-component labelling; SciPy, matplotlib and OpenCV are not required.
- User data location on installed builds: `%LOCALAPPDATA%\Foilcraft\data\`.
- **License:** Foilcraft is released under the GNU General Public License v2.0 (GPL-2.0), in accordance with the bundled XFOIL 6.94 (GPLv2) and PySide6 (LGPLv3). See [LICENSE](LICENSE) for the full license text.


## Third-Party Content & Attribution

Any third-party libraries, code snippets, media, or references included in this project are used under their respective open-source licenses, with permission, or under fair use/dealing principles for educational, research, or commentary purposes. Proper attribution is provided where applicable in the source files or LICENSE/NOTICE documentation.

## Notice & Takedown Procedure

We respect the intellectual property rights of others and have no intention of infringing upon any copyrights or trademarks. If you believe that any content in this repository belongs to you and has been used without proper authorization or attribution, please contact us directly before initiating a formal takedown request.
