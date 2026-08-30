"""
core.ridge_detection
=====================
V2 LEGACY component-based trace selection (`select_trace_component`,
`extract_ridge_centerline`), kept for backward compatibility / the
"Validate Against Reference Script" tool, PLUS the V3 refinement-only
utility `refine_along_curve`.

*** V3 IMPORTANT: nothing in this module decides which trace is the
proton anymore. *** `select_trace_component` /
`extract_ridge_centerline` (the original brightest/nearest-connected-
component selector) are retained only because they are exactly what the
reference V2 script did, and because the Validation tool needs to be able
to reproduce V2 behavior for comparison. `core.pipeline.AnalysisSession`
no longer calls them to identify H+.

The function `core.pipeline` actually calls for V3 is `refine_along_curve`
at the bottom of this file: it performs a LOCAL, per-column intensity-
weighted centroid refinement in a small window straddling an
*already-selected* theoretical curve (produced by
`core.proton_search.search_proton_candidate`). It never looks at
connected components, never picks a "biggest"/"brightest" region, and is
only ever called on the curve the physics-guided search has already
chosen -- it refines sub-pixel positions, it does not choose the species.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from .models import RidgeSettings, RidgeResult


def select_trace_component(signal: np.ndarray, zero_px: Tuple[float, float],
                            settings: RidgeSettings,
                            log: Optional[Callable[[str], None]] = None):
    x0, y0 = zero_px

    # ----------------------------
    # Threshold
    # ----------------------------
    p = np.percentile(signal, settings.trace_threshold_pct)
    mask = ((signal > p) * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    best_label = None
    best_score = -1
    candidate_log = []

    for i in range(1, n_labels):
        x, y, bw, bh, area = stats[i]
        if area < settings.min_component_area:
            continue

        ys, xs = np.where(labels == i)
        if len(xs) == 0:
            continue

        # ------------------------------------------
        # Minimum Euclidean distance to zero point
        # ------------------------------------------
        distance = np.min(np.hypot(xs - x0, ys - y0))
        total_intensity = float(signal[labels == i].sum())

        # ------------------------------------------
        # Combined score
        # ------------------------------------------
        score = total_intensity * np.exp(-distance / 150.0) * np.log1p(area)
        candidate_log.append((i, distance, total_intensity, score))

        if score > best_score:
            best_score = score
            best_label = i

    if log is not None:
        log("Candidate components:")
        for i, distance, intensity, score in candidate_log:
            log(f"  Label {i:2d}  Distance={distance:6.1f}  "
                f"Intensity={intensity:10.0f}  Score={score:10.3g}")

    if best_label is None:
        return None, None

    ys, xs = np.where(labels == best_label)
    component_center_x = np.mean(xs)
    trace_direction = "LEFT" if component_center_x < x0 else "RIGHT"

    return labels == best_label, trace_direction


def extract_ridge_centerline(signal: np.ndarray, zero_px: Tuple[float, float],
                              settings: RidgeSettings,
                              log: Optional[Callable[[str], None]] = None) -> RidgeResult:
    """
    Sub-pixel proton-trace centerline via per-column intensity-weighted
    centroid, restricted to the connected component anchored at the zero
    point. Column weight = net (background-subtracted) integrated
    intensity, used later as a fit weight (brighter columns -> more
    reliable centroid -> higher weight).
    """
    h, w = signal.shape
    x0, y0 = zero_px

    comp_mask, auto_direction = select_trace_component(signal, zero_px, settings, log=log)

    if comp_mask is None:
        return RidgeResult(x=np.array([]), y=np.array([]), weights=np.array([]),
                            trace_direction=None, component_mask=None)

    forced = settings.trace_direction if settings.trace_direction in ("LEFT", "RIGHT") else None
    direction = forced or auto_direction

    if log is not None:
        ys, xs = np.where(comp_mask)
        log(f"Component bounds: x[{xs.min()}, {xs.max()}]  y[{ys.min()}, {ys.max()}]")
        log(f"Scanning {direction} (auto-detected: {auto_direction})")

    xs_out, ys_out, w_out = [], [], []

    if direction == "LEFT":
        x_iter = range(int(x0) - settings.x_margin, -1, -1)
    else:
        x_iter = range(int(x0) + settings.x_margin, w)

    pad = settings.column_local_halfpad

    for xi in x_iter:
        col_mask = comp_mask[:, xi]
        if not col_mask.any():
            continue
        rows = np.nonzero(col_mask)[0]
        y_lo = max(0, int(rows.min()) - pad)
        y_hi = min(h, int(rows.max()) + pad + 1)

        col_vals = signal[y_lo:y_hi, xi].astype(np.float64)
        local_bg = np.percentile(signal[:, xi], 20.0)
        col_net = np.clip(col_vals - local_bg, 0.0, None)

        wsum = col_net.sum()
        if wsum <= 0:
            continue
        y_positions = np.arange(y_lo, y_hi, dtype=np.float64)
        cy = float(np.sum(y_positions * col_net) / wsum)
        xs_out.append(float(xi))
        ys_out.append(cy)
        w_out.append(float(wsum))

    return RidgeResult(
        x=np.array(xs_out),
        y=np.array(ys_out),
        weights=np.array(w_out),
        trace_direction=direction,
        component_mask=comp_mask,
    )


# =============================================================================
# V3: refinement-only utility (NOT used to select which trace is the proton)
# =============================================================================

def refine_along_curve(signal: np.ndarray, x_curve: np.ndarray, y_curve: np.ndarray,
                        half_window: int = 8):
    """Sub-pixel LOCAL intensity-weighted centroid refinement along an
    *already-selected* theoretical curve.

    This is refinement ONLY. It is called exactly once per analysis, on
    the single curve `core.proton_search.search_proton_candidate` has
    already chosen as the winning H+ hypothesis. It never inspects
    connected components, never compares candidate traces against each
    other, and has no way to change which species/direction/curve is
    "the proton" -- that decision has already been made by the physics
    search before this function is ever called.

    For each point on the winning theoretical curve, this looks only in a
    small window straddling the model's predicted y position (not a whole
    connected component) and takes the intensity-weighted centroid of
    that window, background-subtracted using the column's 20th
    percentile (same background convention used throughout the pipeline).

    Returns (x, y, weights) arrays, one entry per curve column with usable
    signal; columns with no net signal in the window are skipped.
    """
    h, w = signal.shape
    xs_out, ys_out, w_out = [], [], []

    for xi_f, yi_f in zip(x_curve, y_curve):
        xi = int(round(xi_f))
        if not (0 <= xi < w):
            continue
        y_lo = max(0, int(round(yi_f)) - half_window)
        y_hi = min(h, int(round(yi_f)) + half_window + 1)
        if y_hi <= y_lo:
            continue

        col_vals = signal[y_lo:y_hi, xi].astype(np.float64)
        local_bg = np.percentile(signal[:, xi], 20.0)
        col_net = np.clip(col_vals - local_bg, 0.0, None)

        wsum = col_net.sum()
        if wsum <= 0:
            continue
        y_positions = np.arange(y_lo, y_hi, dtype=np.float64)
        cy = float(np.sum(y_positions * col_net) / wsum)
        xs_out.append(float(xi))
        ys_out.append(cy)
        w_out.append(float(wsum))

    return np.array(xs_out), np.array(ys_out), np.array(w_out)

