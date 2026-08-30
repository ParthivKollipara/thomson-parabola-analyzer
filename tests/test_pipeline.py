import numpy as np
import tifffile

from core.models import (
    RidgeSettings, ZeroPointSettings, FitSettings, default_parameters,
)
from core.pipeline import AnalysisSession, AnalysisError, analyze_image
from tests.synthetic_data import make_synthetic_shot


def _params_for(x0, y0, e_field_guess=1e5):
    p = default_parameters()
    p.zero_point = ZeroPointSettings(use_manual_roi=True, x_min=int(x0) - 40, x_max=int(x0) + 60,
                                      y_min=int(y0) - 40, y_max=int(y0) + 40)
    p.ridge = RidgeSettings()
    p.fit = FitSettings(e_field_initial_guess=e_field_guess)
    return p


def test_session_full_workflow_step_by_step(tmp_path):
    # V3: use a higher E-field so the synthetic curve has enough curvature
    # to be well-conditioned (see tests/test_fitting.py for the same note).
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, E_field=5e5, trace_direction="RIGHT")
    tif_path = tmp_path / "shot001.tif"
    tifffile.imwrite(str(tif_path), img)

    params = _params_for(80.0, 350.0)
    params.polarity_mode = "normal"  # image already has bright-on-dark polarity
    session = AnalysisSession(params=params)

    session.load_image(tif_path)
    assert session.signal is not None

    zero = session.detect_zero()
    assert abs(zero.x - gt["x0"]) < 3
    assert abs(zero.y - gt["y0"]) < 3

    search = session.search_proton()
    assert search.valid
    assert search.direction == "RIGHT"
    assert len(search.x) > 0

    fit = session.run_fit()
    assert fit.success
    assert fit.direction == "RIGHT"
    assert fit.candidate_score > 0

    species = session.run_species()
    assert len(species) > 0

    spectrum = session.run_spectrum()
    assert len(spectrum.energy_mev) > 0

    result = session.to_result()
    assert result.filepath.endswith("shot001.tif")
    assert result.fit.success
    assert result.proton_search is not None
    assert result.proton_search.valid


def test_session_raises_friendly_errors_out_of_order(tmp_path):
    session = AnalysisSession()
    try:
        session.detect_zero()
        assert False
    except AnalysisError as e:
        assert "Load an image" in str(e)

    img, gt = make_synthetic_shot()
    tif_path = tmp_path / "shot.tif"
    tifffile.imwrite(str(tif_path), img)
    session.load_image(tif_path)

    try:
        session.search_proton()
        assert False
    except AnalysisError as e:
        assert "zero point" in str(e).lower()


def test_session_search_invalid_raises_before_fit(tmp_path):
    """A blank/no-signal image must fail at search_proton, with a clear
    reason -- never silently proceed to a fabricated fit."""
    img = np.full((400, 400), 20.0, dtype=np.float32)
    tif_path = tmp_path / "blank.tif"
    tifffile.imwrite(str(tif_path), img)

    params = default_parameters()
    params.polarity_mode = "normal"
    params.zero_point = ZeroPointSettings(use_manual_roi=True, x_min=150, x_max=250,
                                           y_min=150, y_max=250)
    session = AnalysisSession(params=params)
    session.load_image(tif_path)
    session.detect_zero()

    try:
        session.search_proton()
        assert False, "expected AnalysisError for a blank image"
    except AnalysisError as e:
        assert "no scientifically valid" in str(e).lower()


def test_analyze_image_one_shot_matches_session(tmp_path):
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, E_field=5e5, trace_direction="RIGHT")
    tif_path = tmp_path / "shot002.tif"
    tifffile.imwrite(str(tif_path), img)

    params = _params_for(80.0, 350.0)
    params.polarity_mode = "normal"

    result = analyze_image(tif_path, params)
    assert result.fit.success
    assert abs(result.fit.E_field - gt["E_field"]) / gt["E_field"] < 0.3
    assert len(result.species_scores) > 0
    assert len(result.spectrum.energy_mev) > 0


def test_analyze_image_raises_on_failed_search(tmp_path):
    """Batch/one-shot analysis must raise AnalysisError, not return a
    fabricated AnalysisResult, when no proton candidate is found."""
    img = np.full((400, 400), 20.0, dtype=np.float32)
    tif_path = tmp_path / "blank2.tif"
    tifffile.imwrite(str(tif_path), img)

    params = default_parameters()
    params.polarity_mode = "normal"
    params.zero_point = ZeroPointSettings(use_manual_roi=True, x_min=150, x_max=250,
                                           y_min=150, y_max=250)
    try:
        analyze_image(tif_path, params)
        assert False, "expected AnalysisError"
    except AnalysisError:
        pass
