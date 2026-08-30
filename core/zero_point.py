"""
core.zero_point
================
Automatic zero-point (undeflected beam spot) detection.

This is an unmodified port of section "4. AUTOMATIC ZERO-POINT DETECTION"
of fitting_v2.py: ROI selection (manual pixel box or fractional window) ->
Gaussian blur -> brightest-pixel search -> local-window intensity-weighted
centroid.

Note on the reference script's docstring vs. its executed code: the
docstring above `detect_zero_point()` in fitting_v2.py describes a
"shape-motivated blob detector" using circularity/aspect-ratio/threshold
percentiles (`ZERO_THRESHOLD_PCTS`, `ZERO_MIN_BLOB_AREA_PX`). The function
that is actually executed does not do that -- it finds the single brightest
pixel after a Gaussian blur and takes the intensity-weighted centroid in a
fixed window around it. `circularity` is hard-coded to `1.0` and returned
only as a placeholder. We reproduce exactly what is executed (this
function), not what the docstring describes, and keep the unused
threshold/blob-area settings in `ZeroPointSettings` only for compatibility
with the reference script's config surface.
"""
from __future__ import annotations

import cv2
import numpy as np

from .image_processing import normalize01
from .models import ZeroPointSettings, ZeroPointResult


def detect_zero_point(signal: np.ndarray, settings: ZeroPointSettings) -> ZeroPointResult:
    h, w = signal.shape

    # ---------------------------------------------------------
    # Select ROI
    # ---------------------------------------------------------
    if settings.use_manual_roi:
        x1 = max(0, int(settings.x_min))
        x2 = min(w, int(settings.x_max))
        y1 = max(0, int(settings.y_min))
        y2 = min(h, int(settings.y_max))
    else:
        x1 = int(w * min(settings.search_x_frac))
        x2 = int(w * max(settings.search_x_frac))
        y1 = int(h * min(settings.search_y_frac))
        y2 = int(h * max(settings.search_y_frac))

    strip = signal[y1:y2, x1:x2]

    if strip.size == 0:
        raise ValueError(
            "Zero-point ROI is empty. Adjust Xmin/Xmax/Ymin/Ymax (or the "
            "fractional search window) so it lies within the image bounds."
        )

    # ---------------------------------------------------------
    # Normalize
    # ---------------------------------------------------------
    strip_norm = normalize01(strip)

    # ---------------------------------------------------------
    # Small Gaussian blur -- removes pixel noise while preserving the spot
    # ---------------------------------------------------------
    blur = cv2.GaussianBlur(strip_norm, (0, 0), sigmaX=settings.gaussian_sigma)

    # ---------------------------------------------------------
    # Brightest pixel
    # ---------------------------------------------------------
    yy_peak, xx_peak = np.unravel_index(np.argmax(blur), blur.shape)

    # ---------------------------------------------------------
    # Local window around brightest pixel
    # ---------------------------------------------------------
    hw = settings.half_window
    xs = max(0, xx_peak - hw)
    xe = min(strip.shape[1], xx_peak + hw + 1)
    ys = max(0, yy_peak - hw)
    ye = min(strip.shape[0], yy_peak + hw + 1)

    patch = strip_norm[ys:ye, xs:xe]

    # ---------------------------------------------------------
    # Intensity-weighted centroid
    # ---------------------------------------------------------
    yy_local, xx_local = np.indices(patch.shape)
    weights = patch.astype(np.float64)
    total = weights.sum()

    if total <= 0:
        cx = float(xx_peak)
        cy = float(yy_peak)
    else:
        cx = xs + np.sum(xx_local * weights) / total
        cy = ys + np.sum(yy_local * weights) / total

    confidence = float(blur[yy_peak, xx_peak])

    return ZeroPointResult(
        x=float(x1 + cx),
        y=float(y1 + cy),
        confidence=confidence,
        circularity=1.0,
        search_x1=x1,
        search_x2=x2,
        search_y1=y1,
        search_y2=y2,
    )
