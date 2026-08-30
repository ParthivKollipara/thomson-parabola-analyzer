"""
core.image_processing
======================
I/O and preprocessing: TIFF loading, orientation, polarity selection,
CLAHE + log display enhancement, and background-noise (MAD) estimation.

This is a direct, unmodified port of section "1. I/O AND PREPROCESSING" and
"2. NOISE / BACKGROUND ESTIMATION" of fitting_v2.py. No formulas, thresholds,
or constants were changed -- only module-level globals were turned into
function arguments so the same image can be reprocessed with different
settings without editing source code.

IMPORTANT (display vs. science): `enhance_image` / `display_image` produce
a *display-only* array (CLAHE + log, used only to make the viewer legible).
All scientific calculations (zero point, ridge, fit, species, spectrum) in
this application always operate on `signal`, the polarity-corrected but
otherwise raw-intensity array -- never on the CLAHE/log display array. This
mirrors the reference script exactly.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import tifffile


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_gray_float(img: np.ndarray) -> np.ndarray:
    """Collapse an arbitrary TIFF array to a 2-D float32 grayscale image."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
    elif arr.ndim == 3:
        gray = (arr[..., :3].mean(axis=-1) if arr.shape[-1] >= 3
                 else arr[..., 0]).astype(np.float32)
    else:
        gray = np.squeeze(arr).astype(np.float32)
        if gray.ndim != 2:
            raise ValueError(f"Unsupported TIFF shape: {arr.shape}")
    return np.nan_to_num(gray, nan=0.0, posinf=0.0, neginf=0.0)


def normalize01(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float64)
    arr = arr - np.nanmin(arr)
    m = np.nanmax(arr)
    return arr / m if m > 0 else np.zeros_like(arr)


def _polarity_score(img: np.ndarray) -> float:
    norm = normalize01(img)
    u8 = (norm * 255).astype(np.uint8)
    thr = int(np.percentile(u8, 99.3))
    _, mask = cv2.threshold(u8, thr, 255, cv2.THRESH_BINARY)
    if mask.sum() == 0:
        return -np.inf
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return -np.inf
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    largest, total = areas.max(), areas.sum()
    fill = mask.mean() / 255.0
    return (np.log1p(len(areas)) * np.log1p(total)) / (
        (largest / mask.size + 1e-9) * (fill + 1e-6))


def choose_polarity(gray: np.ndarray) -> Tuple[np.ndarray, str]:
    """
    Pick whichever polarity (direct vs. inverted) produces a small number of
    compact, high-contrast blobs/streaks rather than a single dominant one
    (i.e. sparse bright traces on a dark field, which is what the true IP
    signal looks like once digitized).
    """
    direct = gray.copy()
    inverted = float(np.nanmax(gray)) - gray
    s_d, s_i = _polarity_score(direct), _polarity_score(inverted)
    return (inverted, "invert") if s_i > s_d else (direct, "normal")


def enhance_image(signal: np.ndarray):
    """CLAHE + log enhancement. Returns (display_image, vmin, vmax). Display only."""
    norm = normalize01(signal)
    u8 = (norm * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(20, 20))
    clahe_img = clahe.apply(u8)
    proc = np.log1p(clahe_img.astype(np.float32))
    bright_fraction = np.mean(proc > np.percentile(proc, 99.9))
    vmin = np.percentile(proc, 1)
    vmax = np.percentile(proc, 99.2 if bright_fraction > 0.01 else 99.7)
    return proc, vmin, vmax


def display_image(signal: np.ndarray):
    """Cheaper display-only rescale used for overlay figures (log1p of x50 norm)."""
    proc = np.log1p(normalize01(signal) * 50.0)
    return proc, float(np.percentile(proc, 2)), float(np.percentile(proc, 99.5))


def load_tiff_raw(filepath) -> np.ndarray:
    img = np.asarray(tifffile.imread(str(filepath)))
    return to_gray_float(img)


def apply_orientation(gray: np.ndarray, flip_vertical: bool = False,
                       flip_horizontal: bool = False) -> np.ndarray:
    if flip_vertical:
        gray = np.flipud(gray)
    if flip_horizontal:
        gray = np.fliplr(gray)
    return gray


def apply_polarity(gray: np.ndarray, polarity_mode: str = "auto") -> Tuple[np.ndarray, str]:
    if polarity_mode == "normal":
        return gray.copy(), "normal"
    if polarity_mode == "invert":
        return float(np.nanmax(gray)) - gray, "invert"
    return choose_polarity(gray)


def load_signal_image(filepath, flip_vertical: bool = False, flip_horizontal: bool = False,
                       polarity_mode: str = "auto"):
    """Load TIFF, apply orientation + polarity. Returns (raw_gray, signal, mode)."""
    gray = load_tiff_raw(filepath)
    gray = apply_orientation(gray, flip_vertical, flip_horizontal)
    signal, mode = apply_polarity(gray, polarity_mode)
    return gray, signal, mode


def estimate_background_sigma(signal: np.ndarray) -> float:
    """
    Robust background noise level via the median absolute deviation (MAD) of
    the lower half of the image's intensity distribution, i.e. pixels that
    are very unlikely to belong to any ion trace. Used to turn raw intensity
    differences into detection significances (SNR) for species scoring.
    """
    baseline_mask = signal <= np.percentile(signal, 60.0)
    baseline_vals = signal[baseline_mask]
    med = np.median(baseline_vals)
    mad = np.median(np.abs(baseline_vals - med))
    sigma = 1.4826 * mad  # MAD -> Gaussian-equivalent sigma
    return float(max(sigma, 1e-6))
