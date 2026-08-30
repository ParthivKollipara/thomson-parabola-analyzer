"""
core.curve_scoring
====================
V3. Shared, vectorized "compare a theoretical curve to image evidence"
scoring, used both by the physics-guided proton search
(core.proton_search) and by species ranking (core.species).

Score is always mean-SNR x coverage x continuity, all normalized by the
image's background noise sigma -- NEVER by raw/absolute brightness, area,
or length. This is the mechanism that prevents a bright/long heavy-ion
trace from ever being mistaken for the proton: a curve is only scored on
how well it, specifically, matches significant signal, not on how much
signal is anywhere near it.

  * coverage   = fraction of sampled curve points with SNR above threshold
  * continuity = longest unbroken run of significant points / total points
                 (a curve that is bright in one isolated patch but absent
                 elsewhere scores low here, even if its mean SNR is high)
  * mean_snr   = mean SNR over just the significant points
"""
from __future__ import annotations

import numpy as np


def build_column_cumsum(signal: np.ndarray) -> np.ndarray:
    """Column-wise cumulative sum with a leading zero row, so the windowed
    sum for column x between rows [y1, y2) is `C[y2, x] - C[y1, x]`.
    Computed once per image and reused across every candidate curve
    evaluated in a search -- this is what makes scoring hundreds of
    candidate curves fast enough for interactive use."""
    h, w = signal.shape
    C = np.zeros((h + 1, w), dtype=np.float64)
    np.cumsum(signal, axis=0, out=C[1:])
    return C


def score_curve_against_image(col_cumsum: np.ndarray, h: int, w: int,
                               x_curve: np.ndarray, y_curve: np.ndarray, bg_sigma: float,
                               analysis_width_px: int, bg_offset_px: int,
                               snr_threshold: float) -> dict:
    """Returns dict(score, coverage, continuity, mean_snr, peak_snr)."""
    x_curve = np.asarray(x_curve)
    y_curve = np.asarray(y_curve)
    if len(x_curve) == 0:
        return dict(score=0.0, coverage=0.0, continuity=0.0, mean_snr=0.0, peak_snr=0.0)

    xi = np.round(x_curve).astype(int)
    yi = np.round(y_curve).astype(int)
    in_bounds = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    xi_c = np.clip(xi, 0, w - 1)

    tw = analysis_width_px
    y1 = np.clip(yi - tw, 0, h)
    y2 = np.clip(yi + tw, 0, h)
    yb1 = np.clip(yi + bg_offset_px - tw, 0, h)
    yb2 = np.clip(yi + bg_offset_px + tw, 0, h)

    valid = in_bounds & (y2 > y1) & (yb2 > yb1)

    sig_sum = col_cumsum[y2, xi_c] - col_cumsum[y1, xi_c]
    bg_sum = col_cumsum[yb2, xi_c] - col_cumsum[yb1, xi_c]
    sig_mean = sig_sum / np.maximum(y2 - y1, 1)
    bg_mean = bg_sum / np.maximum(yb2 - yb1, 1)
    snr = np.where(valid, (sig_mean - bg_mean) / bg_sigma, np.nan)

    valid_count = int(np.sum(valid))
    if valid_count < 5:
        return dict(score=0.0, coverage=0.0, continuity=0.0, mean_snr=0.0, peak_snr=0.0)

    significant = np.where(valid, snr > snr_threshold, False)
    coverage = float(np.sum(significant) / valid_count)
    mean_snr = float(np.mean(snr[significant])) if significant.any() else 0.0
    peak_snr = float(np.nanmax(snr))

    sig_int = significant.astype(np.int8)
    sig_int[~valid] = 0
    breaks = np.diff(np.concatenate(([0], sig_int, [0])))
    run_starts = np.where(breaks == 1)[0]
    run_ends = np.where(breaks == -1)[0]
    longest = int(np.max(run_ends - run_starts)) if len(run_starts) else 0
    continuity = float(longest / max(1, valid_count))

    score = mean_snr * coverage * continuity
    return dict(score=score, coverage=coverage, continuity=continuity, mean_snr=mean_snr,
                peak_snr=peak_snr)
