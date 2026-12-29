"""Raster airfoil import: threshold an image and trace the silhouette to coordinates.

Qt-independent (Pillow + NumPy).  The silhouette envelope is extracted per
pixel column (top-most / bottom-most foreground pixel), converted to unit
chord coordinates and normalised with :func:`src.geometry.normalize_airfoil`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["RasterImportResult", "otsu_threshold", "trace_airfoil_from_image", "import_raster_file"]


@dataclass(frozen=True)
class RasterImportResult:
    name: str
    format: str
    geom: object                 # NormalizedAirfoil
    foreground_columns: int
    image_size: tuple[int, int]  # (width, height)


def otsu_threshold(gray: np.ndarray) -> int:
    """Return an Otsu threshold (0..255) for an 8-bit grayscale image."""
    arr = np.asarray(gray)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("expected a non-empty 2-D grayscale image")
    hist = np.bincount(arr.astype(np.uint8).ravel(), minlength=256).astype(float)
    total = hist.sum()
    if total <= 0:
        raise ValueError("image is empty")
    omega = np.cumsum(hist)
    mu = np.cumsum(hist * np.arange(256, dtype=float))
    mu_t = mu[-1]
    denom = omega * (total - omega)
    denom[denom == 0] = np.nan
    sigma_b = (mu_t * omega - mu * total) ** 2 / (total * total * denom)
    idx = int(np.nanargmax(sigma_b))
    return idx if 0 < idx < 255 else 127


def _threshold_mask(gray: np.ndarray, invert: bool = False) -> np.ndarray:
    threshold = otsu_threshold(gray)
    # Default: dark airfoil on a light background.
    mask = gray < threshold if not invert else gray > threshold
    return mask.astype(bool)


def trace_airfoil_from_image(
    image,
    *,
    invert: bool = False,
    adjust: bool = True,
    n_side: int = 100,
    name: str = "Raster airfoil",
) -> RasterImportResult:
    """Trace an airfoil silhouette from a PIL image or a 2-D grayscale array.

    The largest connected foreground component is isolated (removing stray
    text / axes), then for every foreground column the top-most and bottom-most
    pixels give the upper and lower surface.  The resulting surfaces are
    normalised to unit chord and optionally chord-adjusted/resampled by
    :func:`src.geometry.normalize_airfoil`.
    """
    from PIL import Image

    from src.geometry import normalize_airfoil
    from utils.math_utils import largest_connected_component

    if isinstance(image, Image.Image):
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    else:
        arr = np.asarray(image)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)
        if arr.ndim != 2:
            raise ValueError("unsupported image array shape")
        if arr.dtype != np.uint8:
            lo, hi = float(arr.min()), float(arr.max())
            arr = np.zeros_like(arr) if hi <= lo else (arr - lo) / (hi - lo) * 255.0
        gray = arr.astype(np.uint8)
    height, width = gray.shape

    mask = _threshold_mask(gray, invert=invert)
    if not mask.any():
        raise ValueError("No silhouette found in the raster image (threshold produced an empty mask).")

    # Largest 8-connected component, implemented with pure NumPy/Python
    # run-length union-find (no OpenCV/SciPy needed in the packaged app).
    component = largest_connected_component(mask)

    cols = np.where(component.any(axis=0))[0]
    if cols.size < 5:
        raise ValueError("The traced silhouette is too narrow (fewer than 5 foreground columns).")
    x_min, x_max = int(cols[0]), int(cols[-1])
    chord_px = float(x_max - x_min)
    if chord_px <= 1.0:
        raise ValueError("The traced silhouette has zero chord length.")

    # Top-most and bottom-most foreground pixel per column (vectorised).
    rows_idx = np.arange(height, dtype=float)[:, None]
    has_pixel = component.any(axis=0)
    top = np.where(component, rows_idx, np.inf).min(axis=0)
    bottom = np.where(component, rows_idx, -np.inf).max(axis=0)
    valid = has_pixel & np.isfinite(top) & np.isfinite(bottom)
    cols = np.where(valid)[0]
    if cols.size < 5:
        raise ValueError("The traced silhouette has too few valid columns.")

    x_norm = (cols.astype(float) - x_min) / chord_px
    # Reference y at the trailing-edge midpoint; image y points downwards.
    idx_last = cols[-1]
    y_ref = 0.5 * (top[idx_last] + bottom[idx_last])
    y_upper = (y_ref - top[cols]) / chord_px
    y_lower = (y_ref - bottom[cols]) / chord_px

    upper_points = list(zip(x_norm, y_upper))
    lower_points = list(zip(x_norm, y_lower))
    geom = normalize_airfoil(
        upper_points,
        lower_points,
        n_side=int(n_side),
        adjust_chord=bool(adjust),
    )
    return RasterImportResult(
        name=name,
        format="raster",
        geom=geom,
        foreground_columns=int(cols.size),
        image_size=(int(width), int(height)),
    )


def import_raster_file(
    path: str | Path,
    *,
    invert: bool = False,
    adjust: bool = True,
    n_side: int = 100,
) -> RasterImportResult:
    """Load a raster image (.bmp/.gif/.tif/.png/.jpg ...) and trace its airfoil."""
    from PIL import Image, UnidentifiedImageError

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Raster image not found: {p}")
    try:
        with Image.open(p) as img:
            return trace_airfoil_from_image(
                img,
                invert=invert,
                adjust=adjust,
                n_side=n_side,
                name=p.stem,
            )
    except UnidentifiedImageError as exc:
        raise ValueError(f"Unsupported or unreadable raster image: {p.name}") from exc
