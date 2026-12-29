#!/usr/bin/env python3
"""Prepare Foilcraft branding assets for PyInstaller and Inno Setup.

Reads the generated raw PNGs in ``assets/branding/`` and produces:

* ``foilcraft.ico``      multi-resolution Windows icon
                         [16, 24, 32, 48, 64, 128, 256] px (LANCZOS)
* ``wizard_large.bmp``   Inno Setup wizard bitmap, 164 x 314 px, 24-bit RGB
* ``wizard_small.bmp``   55 x 55 px icon bitmap on dark navy #0F172A, 24-bit RGB

Usage:
    python scripts/prepare_branding.py
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BRANDING_DIR = ROOT / "assets" / "branding"

ICON_SIZES = [16, 24, 32, 48, 64, 128, 256]
WIZARD_LARGE_SIZE = (164, 314)
WIZARD_SMALL_SIZE = (55, 55)
NAVY_HEX = "#0F172A"


def _find_source(*names: str) -> Path:
    """Return the first existing branding source (accepts underscore/hyphen variants)."""
    for name in names:
        p = BRANDING_DIR / name
        if p.exists():
            return p
    searched = ", ".join(str(BRANDING_DIR / n) for n in names)
    raise FileNotFoundError(f"Branding source image not found (searched: {searched})")


def _navy_rgba(size: tuple[int, int]) -> Image.Image:
    return Image.new("RGBA", size, NAVY_HEX + "FF")


def _on_navy_rgb(img: Image.Image) -> Image.Image:
    """Flatten any alpha onto the Foilcraft dark navy background as RGB."""
    rgba = img.convert("RGBA")
    bg = _navy_rgba(rgba.size)
    bg.alpha_composite(rgba)
    return bg.convert("RGB")


def _resize_cover(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Scale preserving aspect ratio to cover ``size``, then centre-crop."""
    tw, th = size
    rgba = img.convert("RGBA")
    w, h = rgba.size
    scale = max(tw / float(w), th / float(h))
    nw = max(tw, int(round(w * scale)))
    nh = max(th, int(round(h * scale)))
    resized = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - tw) // 2
    top = (nh - th) // 2
    return resized.crop((left, top, left + tw, top + th))


def _save_rgb_bmp(img: Image.Image, path: Path) -> Path:
    """Save an uncompressed 24-bit RGB BMP (required by Inno Setup)."""
    rgb = img.convert("RGB")
    rgb.save(path, format="BMP")
    return path


def build_icon() -> Path:
    """Create the multi-resolution Windows .ico with LANCZOS resampling."""
    src = _find_source("icon_raw.png", "icon-raw.png")
    with Image.open(src) as raw:
        img = raw.convert("RGBA")
    # Base layer at the largest icon size, resized with LANCZOS.  Pillow's ICO
    # writer derives every requested smaller layer from this base using LANCZOS.
    largest = max(ICON_SIZES)
    base = img.resize((largest, largest), Image.Resampling.LANCZOS)
    out = BRANDING_DIR / "foilcraft.ico"
    base.save(out, format="ICO", sizes=[(s, s) for s in ICON_SIZES])
    return out


def build_wizard_large() -> Path:
    """Resize/crop the wizard artwork to 164 x 314 px 24-bit BMP."""
    src = _find_source("wizard_raw.png")
    with Image.open(src) as raw:
        cropped = _resize_cover(raw, WIZARD_LARGE_SIZE)
    out = BRANDING_DIR / "wizard_large.bmp"
    return _save_rgb_bmp(_on_navy_rgb(cropped), out)


def build_wizard_small() -> Path:
    """Resize the icon to 55 x 55 px on navy #0F172A and save as 24-bit BMP."""
    src = _find_source("icon_raw.png", "icon-raw.png")
    with Image.open(src) as raw:
        resized = raw.convert("RGBA").resize(WIZARD_SMALL_SIZE, Image.Resampling.LANCZOS)
    out = BRANDING_DIR / "wizard_small.bmp"
    return _save_rgb_bmp(_on_navy_rgb(resized), out)


def _verify_bmp_24bit(path: Path, expected_size: tuple[int, int]) -> None:
    with Image.open(path) as img:
        assert img.format == "BMP", f"{path.name}: not a BMP"
        assert img.mode == "RGB", f"{path.name}: expected RGB, got {img.mode}"
        assert img.size == expected_size, f"{path.name}: size {img.size} != {expected_size}"
    data = path.read_bytes()
    assert data[:2] == b"BM", f"{path.name}: bad BMP signature"
    bpp = struct.unpack_from("<H", data, 28)[0]
    compression = struct.unpack_from("<I", data, 30)[0]
    assert bpp == 24, f"{path.name}: expected 24-bit BMP, got {bpp}-bit"
    assert compression == 0, f"{path.name}: expected uncompressed BI_RGB BMP"


def verify_outputs(ico_path: Path, large_path: Path, small_path: Path) -> None:
    with Image.open(ico_path) as ico:
        assert ico.format == "ICO", f"{ico_path.name}: not an ICO"
        layers = sorted(ico.ico.sizes())
        expected = sorted((s, s) for s in ICON_SIZES)
        assert layers == expected, f"ICO layers {layers} != expected {expected}"
        print(f"OK {ico_path}: {len(layers)} layers {layers}")
    _verify_bmp_24bit(large_path, WIZARD_LARGE_SIZE)
    with Image.open(large_path) as img:
        print(f"OK {large_path}: {img.size[0]}x{img.size[1]} px, RGB 24-bit uncompressed")
    _verify_bmp_24bit(small_path, WIZARD_SMALL_SIZE)
    with Image.open(small_path) as img:
        pixel = img.getpixel((0, 0))
        print(f"OK {small_path}: {img.size[0]}x{img.size[1]} px, RGB 24-bit uncompressed, corner={pixel}")


def main() -> int:
    BRANDING_DIR.mkdir(parents=True, exist_ok=True)
    ico_path = build_icon()
    large_path = build_wizard_large()
    small_path = build_wizard_small()
    print(f"Wrote {ico_path.relative_to(ROOT)}")
    print(f"Wrote {large_path.relative_to(ROOT)}")
    print(f"Wrote {small_path.relative_to(ROOT)}")
    verify_outputs(ico_path, large_path, small_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
