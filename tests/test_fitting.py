import numpy as np

from core.fitting import fit_proton_parabola
from core.models import FitSettings, GeometryParameters, RidgeSettings
from core.ridge_detection import extract_ridge_centerline
from core.zero_point import detect_zero_point
from core.models import ZeroPointSettings
from tests.synthetic_data import make_synthetic_shot


def _run_pipeline_to_fit(E_field=8e4, x0=80.0, y0=350.0, trace_direction="RIGHT",
                          refine_zero=False):
    img, gt = make_synthetic_shot(x0=x0, y0=y0, E_field=E_field, trace_direction=trace_direction)
    zp_settings = ZeroPointSettings(use_manual_roi=True, x_min=int(x0) - 40, x_max=int(x0) + 60,
                                     y_min=int(y0) - 40, y_max=int(y0) + 40)
    zero = detect_zero_point(img, zp_settings)
    ridge = extract_ridge_centerline(img, (zero.x, zero.y), RidgeSettings())
    fit = fit_proton_parabola(ridge.x, ridge.y, ridge.weights, (zero.x, zero.y),
                               GeometryParameters(), FitSettings(), ridge.trace_direction,
                               refine_zero=refine_zero)
    return fit, gt, zero


def test_fit_recovers_efield_within_tolerance():
    # NOTE: at low E-field the vertical deflection over the visible trace
    # range is well under 2 px for this geometry/pixel size (0.58 T, 100 mm
    # magnet, 50 um/px) -- the curve is nearly a straight line in the
    # sampled window, so E_field itself becomes weakly identified even
    # though the fitted curve matches the data essentially perfectly (this
    # mirrors the near-degeneracy the reference script's own comments
    # warn about). We use a higher E-field here, where the parabola's
    # curvature is large enough (~12 px of deflection) for E_field to be
    # well-conditioned, so this test actually exercises numerical recovery
    # rather than an ill-posed inverse problem.
    fit, gt, zero = _run_pipeline_to_fit(E_field=5e5)
    assert fit.success
    assert abs(fit.E_field - gt["E_field"]) / gt["E_field"] < 0.25
    assert fit.residual_rms_px < 5.0


def test_fit_matches_measured_ridge_regardless_of_conditioning():
    """Even in the shallow-curvature (ill-conditioned E_field) regime, the
    fitted curve must still reproduce the measured ridge centerline to
    sub-pixel accuracy -- this validates the optimizer/residual wiring
    independently of physical identifiability."""
    fit, gt, zero = _run_pipeline_to_fit(E_field=8e4)
    assert fit.success
    assert fit.residual_rms_px < 2.0


def test_fit_baseline_holds_zero_point_fixed():
    """Reproduces the reference script's executed (not documented) behavior:
    x0/y0 are NOT varied by the default fit."""
    fit, gt, zero = _run_pipeline_to_fit(refine_zero=False)
    assert fit.x0 == zero.x
    assert fit.y0 == zero.y
    assert fit.refine_zero is False


def test_fit_refine_zero_opt_in_can_move_zero():
    fit, gt, zero = _run_pipeline_to_fit(refine_zero=True)
    assert fit.refine_zero is True
    # zero is allowed to move, but should stay close to ground truth thanks
    # to the Tikhonov prior pulling it back toward the detected blob.
    assert abs(fit.x0 - gt["x0"]) < 15.0
    assert abs(fit.y0 - gt["y0"]) < 15.0


def test_fit_left_direction_also_recovers_efield():
    fit, gt, zero = _run_pipeline_to_fit(x0=700.0, E_field=5e5, trace_direction="LEFT")
    assert fit.success
    assert abs(fit.E_field - gt["E_field"]) / gt["E_field"] < 0.3


def test_fit_insufficient_points_fails_gracefully():
    fit = fit_proton_parabola(np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([1.0, 1.0]),
                               (0.0, 0.0), GeometryParameters(), FitSettings(), "RIGHT",
                               min_points_for_fit=15)
    assert fit.success is False
    assert np.isnan(fit.E_field)
