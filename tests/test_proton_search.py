import numpy as np

from core.curve_scoring import build_column_cumsum, score_curve_against_image
from core.image_processing import estimate_background_sigma
from core.models import GeometryParameters, ProtonSearchSettings
from core.physics import theoretical_curve_px
from core.proton_search import search_proton_candidate
from core.ridge_detection import refine_along_curve
from tests.synthetic_data import make_synthetic_shot


def test_search_finds_correct_direction_right():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, E_field=5e5, trace_direction="RIGHT")
    bg_sigma = estimate_background_sigma(img)
    result = search_proton_candidate(img, (gt["x0"], gt["y0"]), GeometryParameters(),
                                      ProtonSearchSettings(), bg_sigma)
    assert result.valid
    assert result.direction == "RIGHT"
    assert result.coverage > 0.5
    assert result.continuity > 0.5


def test_search_finds_correct_direction_left():
    img, gt = make_synthetic_shot(x0=700.0, y0=350.0, E_field=4e5, trace_direction="LEFT")
    bg_sigma = estimate_background_sigma(img)
    result = search_proton_candidate(img, (gt["x0"], gt["y0"]), GeometryParameters(),
                                      ProtonSearchSettings(), bg_sigma)
    assert result.valid
    assert result.direction == "LEFT"


def test_search_ignores_bright_non_physics_decoy():
    """The critical V3 acceptance criterion: a much brighter trace that
    does NOT follow the H+ Thomson-parabola equation must never be
    selected over the real (dimmer) proton trace."""
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, E_field=5e5, trace_direction="RIGHT")
    h, w = img.shape
    # Decoy: a straight bright diagonal streak, ~5x brighter than the real
    # proton trace, that does not match the parabola equation at all.
    for xi in range(100, 750):
        yi = 500 + int(0.05 * xi)
        if 0 <= yi < h:
            img[max(0, yi - 4):yi + 4, xi] += 5000.0

    bg_sigma = estimate_background_sigma(img)
    result = search_proton_candidate(img, (gt["x0"], gt["y0"]), GeometryParameters(),
                                      ProtonSearchSettings(), bg_sigma)
    assert result.valid
    assert result.direction == "RIGHT"
    # refined points must track the real proton curve near y ~ 350, not the
    # decoy which sits around y ~ 500-540
    assert len(result.y) > 0
    assert abs(np.mean(result.y) - 350.0) < 30.0


def test_search_invalid_when_no_signal():
    img = np.full((400, 400), 20.0, dtype=np.float32)
    bg_sigma = estimate_background_sigma(img)
    result = search_proton_candidate(img, (50.0, 50.0), GeometryParameters(),
                                      ProtonSearchSettings(), bg_sigma)
    assert result.valid is False
    assert result.reason != ""


def test_refine_along_curve_tracks_real_signal():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, E_field=5e5, trace_direction="RIGHT")
    x_curve, y_curve = theoretical_curve_px(img.shape, (gt["x0"], gt["y0"]), gt["E_field"], 0.0,
                                             1, 1, GeometryParameters(), "RIGHT")
    xr, yr, wr = refine_along_curve(img, x_curve, y_curve, half_window=8)
    assert len(xr) > 100
    assert np.all(wr > 0)
    # refined y should stay close to the theoretical curve it was seeded from
    interp_y = np.interp(xr, x_curve, y_curve)
    assert np.mean(np.abs(yr - interp_y)) < 3.0


def test_curve_scoring_coverage_continuity_bounds():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, E_field=5e5, trace_direction="RIGHT")
    bg_sigma = estimate_background_sigma(img)
    col_cumsum = build_column_cumsum(img)
    x_curve, y_curve = theoretical_curve_px(img.shape, (gt["x0"], gt["y0"]), gt["E_field"], 0.0,
                                             1, 1, GeometryParameters(), "RIGHT")
    metrics = score_curve_against_image(col_cumsum, *img.shape, x_curve, y_curve, bg_sigma,
                                         11, 40, 3.0)
    assert 0.0 <= metrics["coverage"] <= 1.0
    assert 0.0 <= metrics["continuity"] <= 1.0
    assert metrics["score"] >= 0.0
