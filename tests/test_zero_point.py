import numpy as np

from core.models import ZeroPointSettings
from core.zero_point import detect_zero_point
from tests.synthetic_data import make_synthetic_shot


def test_detect_zero_point_recovers_known_position():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0)
    settings = ZeroPointSettings(use_manual_roi=True, x_min=40, x_max=140, y_min=310, y_max=390)
    result = detect_zero_point(img, settings)
    assert abs(result.x - gt["x0"]) < 2.0
    assert abs(result.y - gt["y0"]) < 2.0
    assert result.confidence > 0


def test_detect_zero_point_empty_roi_raises():
    img, _ = make_synthetic_shot()
    settings = ZeroPointSettings(use_manual_roi=True, x_min=10000, x_max=10001, y_min=0, y_max=10)
    try:
        detect_zero_point(img, settings)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_detect_zero_point_fractional_roi():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, width=800, height=700)
    settings = ZeroPointSettings(use_manual_roi=False, search_x_frac=(0.0, 0.25),
                                  search_y_frac=(0.3, 0.7))
    result = detect_zero_point(img, settings)
    assert abs(result.x - gt["x0"]) < 3.0
    assert abs(result.y - gt["y0"]) < 3.0
