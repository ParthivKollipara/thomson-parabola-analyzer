"""
core.spectrum
=============
Proton energy spectrum extraction.

Unmodified port of section "8. ENERGY SPECTRUM EXTRACTION" of
fitting_v2.py: perpendicular integration across the trace width, background
subtraction from a strip offset in y by `bg_offset_px`, and conversion from
"signal per pixel" to "signal per MeV" via the analytic Jacobian |dE/dx|
(finite-difference of `energy_at_pixel`), rather than the spacing between
sorted energy samples.
"""
from __future__ import annotations

import numpy as np

from .models import SpectrumSettings, SpectrumResult, GeometryParameters
from .physics import parabola_y_px, rotate_points_about, energy_at_pixel


def extract_proton_spectrum(signal: np.ndarray, zero_px, E_field: float, rotation_deg: float,
                             trace_direction: str, geom: GeometryParameters,
                             settings: SpectrumSettings) -> SpectrumResult:
    h, w = signal.shape
    x0, y0 = float(zero_px[0]), float(zero_px[1])

    xs, energies, psl_per_pixel = [], [], []

    if trace_direction == "RIGHT":
        x_iter = range(int(x0) + 10, w)
    elif trace_direction == "LEFT":
        x_iter = range(0, int(x0) - 10)
    else:
        raise RuntimeError(f"Unknown trace direction: {trace_direction}")

    for xi in x_iter:
        yi_f = parabola_y_px(float(xi), x0, y0, 1, 1, E_field, geom, trace_direction)
        xr, yr = rotate_points_about(np.array([xi]), np.array([yi_f]), x0, y0, rotation_deg)
        xi_img, yi_img = xr[0], yr[0]
        yi_round = int(round(yi_img))
        xi_round = int(round(xi_img))
        if not (0 <= xi_round < w):
            continue

        distance = abs(int(x0) - xi)
        tw = settings.trace_width_px + distance // 700
        yi_bg = yi_round + settings.bg_offset_px
        if not (tw < yi_round < h - tw) or not (0 < yi_bg < h - tw):
            continue

        sig = float(signal[yi_round - tw: yi_round + tw, xi_round].sum())
        bg = float(signal[max(0, yi_bg - settings.trace_width_px):
                           min(h, yi_bg + settings.trace_width_px), xi_round].sum())
        net = max(sig - bg, 0.0)

        en = float(energy_at_pixel(float(xi), x0, 1, 1, geom))
        if 0.3 < en < settings.energy_max_mev:
            xs.append(float(xi))
            energies.append(en)
            psl_per_pixel.append(net)

    if len(energies) < 3:
        return SpectrumResult(np.array([]), np.array([]), np.array([]),
                               float("nan"), float("nan"), float("nan"))

    xs_arr = np.array(xs)
    E_arr = np.array(energies)
    P_pix = np.array(psl_per_pixel)

    # Analytic Jacobian |dE/dx| via central differences on the same x grid,
    # in MeV per pixel, then convert pixel counts -> per-MeV.
    dE_dx = np.gradient(E_arr, xs_arr)
    dE_dx = np.where(np.abs(dE_dx) > 1e-9, np.abs(dE_dx), 1e-9)
    P_per_MeV = P_pix / dE_dx

    idx = np.argsort(E_arr)[::-1]
    E_sorted, P_norm_sorted, P_raw_sorted = E_arr[idx], P_per_MeV[idx], P_pix[idx]

    e_min = float(np.min(E_sorted))
    e_max = float(np.max(E_sorted))
    e_peak = float(E_sorted[int(np.argmax(P_raw_sorted))]) if len(P_raw_sorted) else float("nan")

    return SpectrumResult(E_sorted, P_norm_sorted, P_raw_sorted, e_min, e_max, e_peak)
