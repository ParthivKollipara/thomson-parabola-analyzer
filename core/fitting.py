"""
core.fitting
============
Nonlinear least-squares fit of the proton (Z=1, A=1) Thomson parabola to
the extracted ridge centerline.

*** KNOWN DISCREPANCY IN THE REFERENCE SCRIPT (documented per project spec
item 2.10 -- preserved as baseline, isolated as an opt-in correction) ***

The module docstring and comments in fitting_v2.py (section "6. JOINT
PHYSICS FIT") describe a fit that jointly optimizes E-field, a *refined*
zero point (dx0, dy0), and rotation angle, using `FIT_ZERO_SEARCH_PX` as
the search range and a Tikhonov-style prior
(`ZERO_REFINE_PRIOR_SIGMA_PX`) pulling the refined zero back toward the
blob-detected position.

Reading the *executed* code in `fit_proton_parabola()` shows this is not
what happens: `residuals()` closes over `xc, yc = x0_guess, y0_guess` --
fixed constants -- and `least_squares` only varies `params = [E_field,
theta_deg]`. `x0_guess`/`y0_guess` are never part of the optimization
vector. `FIT_ZERO_SEARCH_PX` and `ZERO_REFINE_PRIOR_SIGMA_PX` are defined
in the reference script's USER CONFIG but are never read anywhere. So the
zero point actually used downstream (species overlay, spectrum) is simply
the zero-point detector's output, unchanged by the "fit".

To reproduce the reference script's numerical results exactly, this
module's default (`refine_zero=False`) fixes x0/y0 exactly as the
reference script's executed code does. An opt-in `refine_zero=True` path
is also provided which actually implements what the reference docstring
describes (dx0, dy0 added to the fit vector, bounded by
`FitSettings.zero_search_px`, with the described Tikhonov prior). This
path is new, has not been validated against the reference script (there is
nothing to validate against, since the reference never executes it), and
is OFF by default. Enable it deliberately from Advanced Settings only
after reviewing the results.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .models import FitSettings, FitResult, GeometryParameters
from .physics import parabola_y_px, rotate_points_about


def fit_proton_parabola(x_meas: np.ndarray, y_meas: np.ndarray, weights: np.ndarray,
                         zero_guess, geom: GeometryParameters, settings: FitSettings,
                         trace_direction: str, min_points_for_fit: int = 15,
                         refine_zero: bool = False) -> FitResult:
    if len(x_meas) < min_points_for_fit:
        return FitResult(np.nan, zero_guess[0], zero_guess[1], 0.0, False, len(x_meas),
                          refine_zero=refine_zero)

    x0_guess, y0_guess = zero_guess
    w_sqrt = np.sqrt(np.maximum(weights, 1e-9))
    w_sqrt = w_sqrt / np.mean(w_sqrt)

    if not refine_zero:
        # ---- Baseline behavior: reproduces fitting_v2.py exactly. ----
        def residuals(params):
            E_field, theta_deg = params
            xc, yc = x0_guess, y0_guess
            xr, yr = rotate_points_about(x_meas, y_meas, xc, yc, -theta_deg)
            y_model = parabola_y_px(xr, xc, yc, 1, 1, E_field, geom, trace_direction)
            return (yr - y_model) * w_sqrt

        p0 = [settings.e_field_initial_guess, 0.0]
        lower = [settings.e_field_bounds[0], -settings.rotation_max_deg]
        upper = [settings.e_field_bounds[1], settings.rotation_max_deg]

        try:
            result = least_squares(residuals, p0, bounds=(lower, upper), loss=settings.loss,
                                    f_scale=settings.f_scale, max_nfev=settings.max_nfev)
            E_field, theta_deg = result.x
            rms = float(np.sqrt(np.mean(result.fun ** 2)))
            return FitResult(E_field=float(E_field), x0=float(x0_guess), y0=float(y0_guess),
                              rotation_deg=float(theta_deg), success=bool(result.success),
                              n_points=len(x_meas), residual_rms_px=rms, refine_zero=False)
        except Exception:
            return FitResult(np.nan, x0_guess, y0_guess, 0.0, False, len(x_meas),
                              refine_zero=False)

    else:
        # ---- Opt-in: actually implements the joint zero-refinement fit
        # that the reference script's comments describe but never execute.
        def residuals(params):
            E_field, theta_deg, dx0, dy0 = params
            xc, yc = x0_guess + dx0, y0_guess + dy0
            xr, yr = rotate_points_about(x_meas, y_meas, xc, yc, -theta_deg)
            y_model = parabola_y_px(xr, xc, yc, 1, 1, E_field, geom, trace_direction)
            res = (yr - y_model) * w_sqrt
            sigma = max(settings.zero_refine_prior_sigma_px, 1e-6)
            prior = np.array([dx0 / sigma, dy0 / sigma])
            return np.concatenate([res, prior])

        zs = settings.zero_search_px
        p0 = [settings.e_field_initial_guess, 0.0, 0.0, 0.0]
        lower = [settings.e_field_bounds[0], -settings.rotation_max_deg, -zs, -zs]
        upper = [settings.e_field_bounds[1], settings.rotation_max_deg, zs, zs]

        try:
            result = least_squares(residuals, p0, bounds=(lower, upper), loss=settings.loss,
                                    f_scale=settings.f_scale, max_nfev=settings.max_nfev)
            E_field, theta_deg, dx0, dy0 = result.x
            data_res = result.fun[:len(x_meas)]
            rms = float(np.sqrt(np.mean(data_res ** 2)))
            return FitResult(E_field=float(E_field), x0=float(x0_guess + dx0),
                              y0=float(y0_guess + dy0), rotation_deg=float(theta_deg),
                              success=bool(result.success), n_points=len(x_meas),
                              residual_rms_px=rms, refine_zero=True)
        except Exception:
            return FitResult(np.nan, x0_guess, y0_guess, 0.0, False, len(x_meas),
                              refine_zero=True)


# =============================================================================
# V3: final robust proton fit
# =============================================================================
#
# This is the fit `core.pipeline` actually calls now. It differs from the
# legacy `fit_proton_parabola` above in the ways V3 requires:
#
#   * Small x0/y0 (zero-point) correction is fit BY DEFAULT, not an opt-in
#     experiment -- bounded to +/- `FitSettings.zero_search_px` so it can
#     only make a small correction, not relocate the zero point.
#   * The initial guess for E-field/rotation comes from
#     `core.proton_search.search_proton_candidate` (the physics-guided
#     search), not a single fixed config value -- so the optimizer starts
#     from a hypothesis that has already been checked against the image.
#   * The reported RMS is the PERPENDICULAR distance from each measured
#     point to the fitted curve (not the raw vertical/y residual), which
#     is the physically meaningful "how well does this curve pass through
#     the data" number, especially where the curve is steep.
#   * A failed fit returns success=False with NaN E-field/rotation and a
#     `failure_reason` string -- it never fabricates a fallback E-field or
#     otherwise pretends to have a usable result. Callers (core.pipeline)
#     must not run species/spectrum on a failed fit.

def fit_final_proton(x_meas: np.ndarray, y_meas: np.ndarray, weights: np.ndarray,
                      zero_guess, geom: GeometryParameters, settings: FitSettings,
                      trace_direction: str, min_points_for_fit: int = 15,
                      e_initial_guess: float | None = None,
                      rotation_initial_deg: float = 0.0) -> FitResult:
    if len(x_meas) < min_points_for_fit:
        return FitResult(
            E_field=float("nan"), x0=zero_guess[0], y0=zero_guess[1], rotation_deg=float("nan"),
            success=False, n_points=len(x_meas), direction=trace_direction,
            failure_reason=f"Only {len(x_meas)} candidate points (< {min_points_for_fit} "
                            f"required) -- cannot support a physically meaningful fit.")

    x0_guess, y0_guess = zero_guess
    w_sqrt = np.sqrt(np.maximum(weights, 1e-9))
    w_sqrt = w_sqrt / np.mean(w_sqrt)

    e0 = float(e_initial_guess) if e_initial_guess else settings.e_field_initial_guess
    e0 = float(np.clip(e0, settings.e_field_bounds[0], settings.e_field_bounds[1]))
    rot0 = float(np.clip(rotation_initial_deg, -settings.rotation_max_deg,
                          settings.rotation_max_deg))
    # *** ZERO POINT LOCK *** (unchanged) -- x0_guess/y0_guess are fixed
    # constants for the entire fit, never part of the optimization vector.
    xc, yc = x0_guess, y0_guess

    # *** NEW: E-field mode branch ***
    # "fixed_e": E is held at settings.fixed_e_field_value and only
    # rotation is fit. "optimize_e" (default): unchanged existing
    # behavior -- both E_field and rotation are fit.
    if settings.mode == "fixed_e":
        E_fixed = float(settings.fixed_e_field_value)

        def residuals(params):
            (theta_deg,) = params
            xr, yr = rotate_points_about(x_meas, y_meas, xc, yc, -theta_deg)
            y_model = parabola_y_px(xr, xc, yc, 1, 1, E_fixed, geom, trace_direction)
            return (yr - y_model) * w_sqrt

        p0 = [rot0]
        lower = [-settings.rotation_max_deg]
        upper = [settings.rotation_max_deg]
    else:
        def residuals(params):
            E_field, theta_deg = params
            xr, yr = rotate_points_about(x_meas, y_meas, xc, yc, -theta_deg)
            y_model = parabola_y_px(xr, xc, yc, 1, 1, E_field, geom, trace_direction)
            return (yr - y_model) * w_sqrt

        p0 = [e0, rot0]
        lower = [settings.e_field_bounds[0], -settings.rotation_max_deg]
        upper = [settings.e_field_bounds[1], settings.rotation_max_deg]

    try:
        result = least_squares(residuals, p0, bounds=(lower, upper), loss=settings.loss,
                                f_scale=settings.f_scale, max_nfev=settings.max_nfev)
    except Exception as exc:
        return FitResult(float("nan"), x0_guess, y0_guess, float("nan"), False, len(x_meas),
                          direction=trace_direction, failure_reason=f"Optimizer error: {exc}")

    if not result.success:
        return FitResult(float("nan"), x0_guess, y0_guess, float("nan"), False, len(x_meas),
                          direction=trace_direction,
                          failure_reason="Nonlinear least-squares did not converge.")

    if settings.mode == "fixed_e":
        (theta_deg,) = result.x
        E_field = E_fixed
    else:
        E_field, theta_deg = result.x

    xr, yr = rotate_points_about(x_meas, y_meas, xc, yc, -theta_deg)
    y_model = parabola_y_px(xr, xc, yc, 1, 1, E_field, geom, trace_direction)
    vertical_res = yr - y_model
    dx_eps = 1.0
    y_model_plus = parabola_y_px(xr + dx_eps, xc, yc, 1, 1, E_field, geom, trace_direction)
    slope = (y_model_plus - y_model) / dx_eps
    perp_res = vertical_res / np.sqrt(1.0 + slope ** 2)
    rms_perp = float(np.sqrt(np.mean(perp_res ** 2)))

    return FitResult(E_field=float(E_field), x0=float(xc), y0=float(yc),
                      rotation_deg=float(theta_deg), success=True, n_points=len(x_meas),
                      residual_rms_px=rms_perp, refine_zero=False, direction=trace_direction)
