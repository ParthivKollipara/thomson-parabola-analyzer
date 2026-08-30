import numpy as np

from core.models import RidgeSettings
from core.ridge_detection import extract_ridge_centerline
from tests.synthetic_data import make_synthetic_shot


def test_ridge_extraction_right_direction():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, trace_direction="RIGHT")
    settings = RidgeSettings()
    result = extract_ridge_centerline(img, (gt["x0"], gt["y0"]), settings)
    assert result.trace_direction == "RIGHT"
    assert len(result.x) > settings.min_points_for_fit
    assert np.all(result.x > gt["x0"])


def test_ridge_extraction_left_direction():
    img, gt = make_synthetic_shot(x0=700.0, y0=350.0, trace_direction="LEFT")
    settings = RidgeSettings()
    result = extract_ridge_centerline(img, (gt["x0"], gt["y0"]), settings)
    assert result.trace_direction == "LEFT"
    assert len(result.x) > settings.min_points_for_fit
    assert np.all(result.x < gt["x0"])


def test_ridge_forced_direction_override():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, trace_direction="RIGHT")
    settings = RidgeSettings(trace_direction="RIGHT")
    result = extract_ridge_centerline(img, (gt["x0"], gt["y0"]), settings)
    assert result.trace_direction == "RIGHT"


def test_ridge_no_trace_returns_none_direction():
    # Perfectly flat image: no pixel is strictly greater than the threshold
    # percentile, so the mask is empty and no component can be selected.
    img = np.full((400, 400), 20.0, dtype=np.float32)
    settings = RidgeSettings()
    result = extract_ridge_centerline(img, (50.0, 50.0), settings)
    assert result.trace_direction is None
    assert len(result) == 0


def test_ridge_weights_are_positive():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, trace_direction="RIGHT")
    settings = RidgeSettings()
    result = extract_ridge_centerline(img, (gt["x0"], gt["y0"]), settings)
    assert np.all(result.weights > 0)
