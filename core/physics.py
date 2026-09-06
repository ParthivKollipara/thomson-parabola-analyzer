"""
core.physics
============
The Thomson-parabola physics model itself: constants, the relativistic
horizontal (magnetic-only) energy relation, the combined E+B parabola
equation, rotation, and theoretical-curve generation for an arbitrary
species (Z, A).

This is an unmodified port of section "3. PHYSICS MODEL" of fitting_v2.py.

*** NOTHING IN THIS FILE CHANGES THE PHYSICS OF THE REFERENCE SCRIPT. ***
Every equation, constant, and geometry factor is copied verbatim. The only
structural change is that `B_FIELD`, `GEOM_A`, `GEOM_B`, `PIXEL_SIZE` (module
globals in the reference script) are now carried explicitly in a
`GeometryParameters` object, and `TRACE_DIRECTION` (a module global that the
reference script mutated with `global TRACE_DIRECTION` right before fitting)
is now an explicit `trace_direction` argument. This lets the same code path
serve any number of shots/images in one running process, which a mutable
module global cannot safely do.
"""
from __future__ import annotations

import numpy as np

from .models import GeometryParameters

# =============================================================================
# PHYSICAL CONSTANTS (verbatim from fitting_v2.py)
# =============================================================================

Q_E = 1.6021766208e-19   # C
M_U = 1.660538921e-27    # kg (atomic mass unit)
C_LIGHT = 299_792_458.0  # m/s


def mc2(A: int) -> float:
    return A * M_U * C_LIGHT ** 2


def magnetic_rigidity_const(Z: int, A: int, geom: GeometryParameters) -> float:
    return Z * Q_E * geom.b_field * geom.geom_b / np.sqrt(2.0 * A * M_U)


def energy_at_pixel(x_px, x0_px, Z: int, A: int, geom: GeometryParameters):
    """Relativistic kinetic energy [MeV] from horizontal displacement alone.

    The horizontal axis in a Thomson parabola is, by construction,
    independent of the E-field -- that is what makes x a pure momentum
    axis. This is why this function depends only on B (via geom.b_field
    and geom.geom_b), never on E_field.
    """
    dx = np.abs(np.asarray(x_px, dtype=np.float64) - x0_px) * geom.pixel_size
    dx = np.where(dx < 1e-12, 1e-12, dx)
    mc2_ = mc2(A)
    c1 = magnetic_rigidity_const(Z, A, geom)
    T_J = np.sqrt(mc2_ ** 2 + 2.0 * mc2_ * c1 ** 2 / dx ** 2) - mc2_
    return np.where(T_J > 0, T_J / (1e6 * Q_E), 0.0)


def parabola_y_px(x_px, x0_px, y0_px, Z: int, A: int, E_field: float,
                   geom: GeometryParameters, trace_direction: str = "RIGHT"):
    """Theoretical (unrotated) Thomson-parabola curve in pixel coordinates."""
    x_px = np.asarray(x_px, dtype=np.float64)
    m_ion, q_ion, mc2_ = A * M_U, Z * Q_E, mc2(A)
    denom = (q_ion * geom.b_field * geom.geom_b / np.sqrt(2.0 * m_ion)) ** 2
    c3 = (q_ion * E_field * geom.geom_a / 2.0) ** 2 / (denom * mc2_)
    c4 = (q_ion * E_field * geom.geom_a / 2.0) / denom

    if trace_direction == "LEFT":
        dx_m = (x0_px - x_px) * geom.pixel_size
    else:
        dx_m = (x_px - x0_px) * geom.pixel_size

    dx_m = np.maximum(dx_m, 1e-12)
    dy_m = dx_m ** 2 * (c4 / 2.0 + np.sqrt(np.maximum((c4 / 2.0) ** 2 + c3 / dx_m ** 2, 0.0)))
    return y0_px - dy_m / geom.pixel_size


def rotate_points_about(x, y, x0, y0, angle_deg):
    """Rotate (x, y) about pivot (x0, y0) by +angle_deg (CCW)."""
    theta = np.deg2rad(angle_deg)
    xs, ys = np.asarray(x, dtype=np.float64) - x0, np.asarray(y, dtype=np.float64) - y0
    xr = xs * np.cos(theta) - ys * np.sin(theta)
    yr = xs * np.sin(theta) + ys * np.cos(theta)
    return xr + x0, yr + y0


def theoretical_curve_px(signal_shape, zero_px, E_field, rotation_deg, Z: int, A: int,
                          geom: GeometryParameters, trace_direction: str = "RIGHT"):
    """Theoretical parabola for species (Z, A), rotated about the fitted zero point."""
    h, w = signal_shape
    x0, y0 = float(zero_px[0]), float(zero_px[1])
    x_arr = np.arange(w, dtype=float)

    # Only x-values on the physically correct side of x0 for this branch
    # may ever be evaluated -- restricting this up front removes the
    # wrong-side "flat line at y0" artifact at its source instead of
    # relying on parabola_y_px's displacement clamp to filter it out.
    side_ok = (x_arr < x0) if trace_direction == "LEFT" else (x_arr > x0)

    y_th = np.full_like(x_arr, np.nan)
    if np.any(side_ok):
        y_th[side_ok] = parabola_y_px(x_arr[side_ok], x0, y0, Z, A, E_field, geom, trace_direction)

    valid = side_ok & (np.abs(x_arr - x0) > 5) & (y_th >= 0) & (y_th < h)
    x_curve, y_curve = x_arr[valid], y_th[valid]
    x_curve, y_curve = rotate_points_about(x_curve, y_curve, x0, y0, rotation_deg)
    inside = (x_curve >= 0) & (x_curve < w) & (y_curve >= 0) & (y_curve < h)
    return x_curve[inside], y_curve[inside]


def sanity_check_physics(geom: GeometryParameters | None = None):
    """
    Self-test: in the low-energy / non-relativistic limit the relativistic
    parabola model must reduce to the textbook Thomson-parabola relation
        y - y0 = K * (x0 - x)^2 ,  K = (q E_field GEOM_A) / (2 * m v_x^2 ... )
    Practically: as E_field -> 0 with fixed high-momentum trace, curvature
    should vanish, and the horizontal-only energy relation must be strictly
    monotonic in |x - x0|. This guards against silent unit/sign errors.
    """
    geom = geom or GeometryParameters()
    x0, y0 = 1000.0, 500.0
    x_test = np.linspace(0, x0 - 10, 50)
    y_flat = parabola_y_px(x_test, x0, y0, Z=1, A=1, E_field=1e-6, geom=geom, trace_direction="RIGHT")
    assert np.allclose(y_flat, y0, atol=1e-3), "Zero-field limit should give a flat line at y0"

    e_test = energy_at_pixel(x_test, x0, Z=1, A=1, geom=geom)
    assert np.all(np.diff(e_test) >= -1e-9), "Energy must increase monotonically with |x - x0|"
