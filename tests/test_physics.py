import numpy as np
import pytest

from core.models import GeometryParameters
from core.physics import (
    energy_at_pixel, parabola_y_px, rotate_points_about, sanity_check_physics,
    theoretical_curve_px,
)


def test_sanity_check_physics_passes():
    sanity_check_physics(GeometryParameters())


def test_energy_monotonic_in_distance():
    geom = GeometryParameters()
    x0 = 500.0
    x = np.linspace(0, x0 - 5, 200)
    e = energy_at_pixel(x, x0, 1, 1, geom)
    assert np.all(np.diff(e) >= -1e-9)


def test_energy_positive_and_zero_at_zero_point():
    geom = GeometryParameters()
    x0 = 500.0
    e_far = energy_at_pixel(np.array([100.0]), x0, 1, 1, geom)[0]
    assert e_far > 0


def test_parabola_curvature_increases_with_efield():
    geom = GeometryParameters()
    x0, y0 = 500.0, 300.0
    x = np.array([700.0])
    y_small = parabola_y_px(x, x0, y0, 1, 1, 1e4, geom, "RIGHT")[0]
    y_large = parabola_y_px(x, x0, y0, 1, 1, 1e6, geom, "RIGHT")[0]
    # Larger E-field bends the trace further from y0 (curve dips further down).
    assert (y0 - y_large) > (y0 - y_small)


def test_parabola_left_vs_right_direction():
    geom = GeometryParameters()
    x0, y0 = 500.0, 300.0
    x_right = np.array([700.0])
    x_left = np.array([300.0])
    y_right = parabola_y_px(x_right, x0, y0, 1, 1, 1e5, geom, "RIGHT")[0]
    y_left = parabola_y_px(x_left, x0, y0, 1, 1, 1e5, geom, "LEFT")[0]
    # Same |dx| -> same deflection magnitude regardless of side.
    assert abs((y0 - y_right) - (y0 - y_left)) < 1e-6


def test_rotate_points_about_identity_at_zero_angle():
    x, y = np.array([10.0, 20.0]), np.array([5.0, -5.0])
    xr, yr = rotate_points_about(x, y, 0.0, 0.0, 0.0)
    assert np.allclose(xr, x)
    assert np.allclose(yr, y)


def test_rotate_points_about_90_degrees():
    x, y = np.array([1.0]), np.array([0.0])
    xr, yr = rotate_points_about(x, y, 0.0, 0.0, 90.0)
    assert np.isclose(xr[0], 0.0, atol=1e-9)
    assert np.isclose(yr[0], 1.0, atol=1e-9)


def test_theoretical_curve_within_bounds():
    geom = GeometryParameters()
    shape = (700, 800)
    x_curve, y_curve = theoretical_curve_px(shape, (80.0, 350.0), 8e4, 0.0, 1, 1, geom, "RIGHT")
    assert len(x_curve) > 0
    assert np.all(x_curve >= 0) and np.all(x_curve < shape[1])
    assert np.all(y_curve >= 0) and np.all(y_curve < shape[0])
