import numpy as np

from core.models import IonSpecies, SpeciesSettings, SpectrumSettings, GeometryParameters
from core.species import score_species_candidates
from core.spectrum import extract_proton_spectrum
from tests.synthetic_data import make_synthetic_shot


def test_species_ranks_proton_top_for_proton_trace():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, E_field=8e4, trace_direction="RIGHT")
    settings = SpeciesSettings(species_list=[
        IonSpecies("H+", 1, 1), IonSpecies("C6+", 6, 12), IonSpecies("O8+", 8, 16),
    ])
    scores = score_species_candidates(img, (gt["x0"], gt["y0"]), gt["E_field"], 0.0,
                                       bg_sigma=2.0, geom=GeometryParameters(),
                                       settings=settings, trace_direction="RIGHT")
    ranked = sorted(scores, key=lambda s: s.rank)
    assert ranked[0].label == "H+"
    assert ranked[0].score > 0


def test_species_scores_non_negative():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0)
    scores = score_species_candidates(img, (gt["x0"], gt["y0"]), gt["E_field"], 0.0,
                                       bg_sigma=2.0, geom=GeometryParameters(),
                                       settings=SpeciesSettings(), trace_direction="RIGHT")
    assert all(s.score >= 0 for s in scores)
    assert all(0.0 <= s.coverage <= 1.0 for s in scores)


def test_spectrum_extraction_basic():
    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, E_field=8e4, trace_direction="RIGHT")
    spec = extract_proton_spectrum(img, (gt["x0"], gt["y0"]), gt["E_field"], 0.0, "RIGHT",
                                    GeometryParameters(), SpectrumSettings())
    assert len(spec.energy_mev) > 0
    assert spec.e_min <= spec.e_peak <= spec.e_max or np.isnan(spec.e_peak)
    assert np.all(spec.psl_per_mev >= 0)


def test_spectrum_left_direction():
    img, gt = make_synthetic_shot(x0=700.0, y0=350.0, E_field=6e4, trace_direction="LEFT")
    spec = extract_proton_spectrum(img, (gt["x0"], gt["y0"]), gt["E_field"], 0.0, "LEFT",
                                    GeometryParameters(), SpectrumSettings())
    assert len(spec.energy_mev) > 0
