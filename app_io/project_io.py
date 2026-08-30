"""
app_io.project_io
==================
Project save/load as JSON. Persists everything needed to restore an
analysis session without re-running every stage from scratch:

  * source image path
  * full AnalysisParameters (geometry, zero/ridge/fit/spectrum/species
    settings, polarity/orientation)
  * zero point, ridge (points + direction), fit, species scores, and
    spectrum results, so re-opening a project is instant
  * output/export settings last used

Large per-pixel arrays (the loaded image itself) are intentionally NOT
embedded in the project file -- the project stores the source path and
reloads the TIFF from disk when opened, exactly as the reference script's
own INPUT_DIR/OUTPUT_DIR config pointed at files on disk rather than
embedding them. Ridge centerline points (typically hundreds, not millions,
of values) ARE stored, so the overlay can be redrawn immediately even
before the user re-runs "Detect Ridge".
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np

from core.models import (
    AnalysisParameters, FitResult, GeometryParameters, IonSpecies, RidgeResult, RidgeSettings,
    SpeciesScore, SpeciesSettings, SpectrumResult, SpectrumSettings, ZeroPointResult,
    ZeroPointSettings, FitSettings,
)

PROJECT_FILE_VERSION = 1


def _ndarray_to_list(arr) -> list:
    if arr is None:
        return []
    return np.asarray(arr).tolist()


def params_to_dict(params: AnalysisParameters) -> dict:
    d = asdict(params)
    return d


def params_from_dict(d: dict) -> AnalysisParameters:
    geometry = GeometryParameters(**d.get("geometry", {}))
    zp = d.get("zero_point", {})
    zero_point = ZeroPointSettings(**{
        **zp,
        "search_x_frac": tuple(zp.get("search_x_frac", (0.0, 0.20))),
        "search_y_frac": tuple(zp.get("search_y_frac", (0.0, 0.50))),
        "threshold_pcts": tuple(zp.get("threshold_pcts", (99.7, 99.5, 99.0, 98.0, 97.0, 95.0))),
    })
    ridge = RidgeSettings(**d.get("ridge", {}))
    fitd = d.get("fit", {})
    fit_settings = FitSettings(**{
        **fitd,
        "e_field_bounds": tuple(fitd.get("e_field_bounds", (1e3, 1e8))),
    })
    spectrum = SpectrumSettings(**d.get("spectrum", {}))
    sp = d.get("species", {})
    species_list = [IonSpecies(**s) for s in sp.get("species_list", [])] or None
    species = SpeciesSettings(
        min_coverage=sp.get("min_coverage", 0.15),
        snr_threshold=sp.get("snr_threshold", 3.0),
        **({"species_list": species_list} if species_list else {}),
    )
    return AnalysisParameters(
        geometry=geometry, zero_point=zero_point, ridge=ridge, fit=fit_settings,
        spectrum=spectrum, species=species,
        polarity_mode=d.get("polarity_mode", "auto"),
        flip_vertical=d.get("flip_vertical", False),
        flip_horizontal=d.get("flip_horizontal", False),
    )


def save_project(path, filepath: Optional[str], params: AnalysisParameters,
                  zero_point: Optional[ZeroPointResult] = None,
                  ridge: Optional[RidgeResult] = None,
                  fit: Optional[FitResult] = None,
                  species_scores=None,
                  spectrum: Optional[SpectrumResult] = None) -> Path:
    doc = {
        "version": PROJECT_FILE_VERSION,
        "source_image": str(filepath) if filepath else None,
        "parameters": params_to_dict(params),
    }

    if zero_point is not None:
        doc["zero_point"] = asdict(zero_point)

    if ridge is not None:
        doc["ridge"] = {
            "x": _ndarray_to_list(ridge.x),
            "y": _ndarray_to_list(ridge.y),
            "weights": _ndarray_to_list(ridge.weights),
            "trace_direction": ridge.trace_direction,
        }

    if fit is not None:
        doc["fit"] = asdict(fit)

    if species_scores:
        doc["species_scores"] = [asdict(s) for s in species_scores]

    if spectrum is not None:
        doc["spectrum"] = {
            "energy_mev": _ndarray_to_list(spectrum.energy_mev),
            "psl_per_mev": _ndarray_to_list(spectrum.psl_per_mev),
            "psl_raw": _ndarray_to_list(spectrum.psl_raw),
            "e_min": spectrum.e_min, "e_max": spectrum.e_max, "e_peak": spectrum.e_peak,
        }

    out = Path(path)
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out


def load_project(path):
    """Returns a dict with keys: source_image, parameters (AnalysisParameters),
    zero_point (ZeroPointResult|None), ridge (RidgeResult|None), fit
    (FitResult|None), species_scores (list), spectrum (SpectrumResult|None)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))

    params = params_from_dict(doc.get("parameters", {}))

    zero_point = ZeroPointResult(**doc["zero_point"]) if doc.get("zero_point") else None

    ridge = None
    if doc.get("ridge"):
        r = doc["ridge"]
        ridge = RidgeResult(x=np.array(r["x"]), y=np.array(r["y"]),
                             weights=np.array(r["weights"]),
                             trace_direction=r.get("trace_direction"))

    fit = FitResult(**doc["fit"]) if doc.get("fit") else None

    species_scores = [SpeciesScore(**s) for s in doc.get("species_scores", [])]

    spectrum = None
    if doc.get("spectrum"):
        s = doc["spectrum"]
        spectrum = SpectrumResult(
            energy_mev=np.array(s["energy_mev"]), psl_per_mev=np.array(s["psl_per_mev"]),
            psl_raw=np.array(s["psl_raw"]), e_min=s["e_min"], e_max=s["e_max"],
            e_peak=s["e_peak"])

    return {
        "source_image": doc.get("source_image"),
        "parameters": params,
        "zero_point": zero_point,
        "ridge": ridge,
        "fit": fit,
        "species_scores": species_scores,
        "spectrum": spectrum,
    }
