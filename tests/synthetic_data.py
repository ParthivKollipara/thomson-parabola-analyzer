"""
tests.conftest / synthetic_data
================================
Synthetic Thomson-parabola image generator used across the backend tests.
Builds a fake image-plate scan with a bright zero spot and a proton trace
following the exact same physics model as core.physics, so we can assert
the pipeline recovers known ground-truth parameters.
"""
from __future__ import annotations

import numpy as np

from core.models import GeometryParameters
from core.physics import parabola_y_px


def make_synthetic_shot(width=800, height=700, x0=80.0, y0=350.0,
                         E_field=8.0e4, rotation_deg=0.0, trace_direction="RIGHT",
                         geom: GeometryParameters | None = None, noise_sigma=2.0, seed=0):
    """Build a synthetic proton-trace image plate image + ground truth dict."""
    rng = np.random.default_rng(seed)
    geom = geom or GeometryParameters()

    img = rng.normal(loc=20.0, scale=noise_sigma, size=(height, width)).astype(np.float64)
    img = np.clip(img, 0, None)

    # Bright, roughly Gaussian zero spot.
    yy, xx = np.indices(img.shape)
    spot = 4000.0 * np.exp(-(((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 3.0 ** 2)))
    img += spot

    # Proton trace: sample the theoretical parabola across a range of x,
    # and paint a Gaussian cross-section of finite width & intensity that
    # decays with distance from zero (mimics falling PSL with energy).
    if trace_direction == "RIGHT":
        x_samples = np.arange(int(x0) + 30, width - 5)
    else:
        x_samples = np.arange(5, int(x0) - 30)

    y_theory = parabola_y_px(x_samples.astype(float), x0, y0, 1, 1, E_field, geom, trace_direction)
    valid = (y_theory >= 5) & (y_theory < height - 5)
    x_samples = x_samples[valid]
    y_theory = y_theory[valid]

    for xi, yi in zip(x_samples, y_theory):
        distance = abs(xi - x0)
        amp = 900.0 * np.exp(-distance / 350.0) + 40.0
        y_lo = max(0, int(yi) - 15)
        y_hi = min(height, int(yi) + 16)
        yrange = np.arange(y_lo, y_hi)
        img[y_lo:y_hi, int(xi)] += amp * np.exp(-((yrange - yi) ** 2) / (2 * 3.0 ** 2))

    ground_truth = dict(x0=x0, y0=y0, E_field=E_field, rotation_deg=rotation_deg,
                         trace_direction=trace_direction)
    return img.astype(np.float32), ground_truth
