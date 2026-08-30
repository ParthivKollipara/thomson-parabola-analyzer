"""
core.species
============
V3. Background-normalized species identification / ranking, using the
same SNR x coverage x continuity scorer (`core.curve_scoring`) as the
physics-guided proton search, applied to the final fitted geometry.

Species identification always runs AFTER the final proton geometry (zero
point, E-field, rotation, direction) has been established by
`core.proton_search` + `core.fitting.fit_final_proton` -- it never
influences which trace was selected as H+.

For each candidate species (Z, A) the theoretical curve is generated from
the FINAL fitted proton geometry, and scored exactly like a proton
candidate would be: mean SNR of significant points, spatial coverage, and
continuity (longest unbroken significant run). A species only receives a
non-zero score if it clears BOTH `min_coverage` and `min_continuity` --
this prevents long low-energy curve segments from scoring purely by
length, and prevents a curve from ranking highly merely because it
crosses one bright but disconnected patch of background.
"""
from __future__ import annotations

from typing import List

import numpy as np

from .curve_scoring import build_column_cumsum, score_curve_against_image
from .models import SpeciesSettings, SpeciesScore, GeometryParameters
from .physics import theoretical_curve_px


def score_species_candidates(signal: np.ndarray, zero_px, E_field: float, rotation_deg: float,
                              bg_sigma: float, geom: GeometryParameters,
                              settings: SpeciesSettings, trace_direction: str = "RIGHT",
                              trace_width_px: int = 11, bg_offset_px: int = 40
                              ) -> List[SpeciesScore]:
    h, w = signal.shape
    col_cumsum = build_column_cumsum(signal)
    out: List[SpeciesScore] = []

    for sp in settings.species_list:
        label, Z, A = sp.label, sp.Z, sp.A
        x_curve, y_curve = theoretical_curve_px(signal.shape, zero_px, E_field, rotation_deg,
                                                  Z, A, geom, trace_direction)
        metrics = score_curve_against_image(col_cumsum, h, w, x_curve, y_curve, bg_sigma,
                                             trace_width_px, bg_offset_px, settings.snr_threshold)

        clears_thresholds = (metrics["coverage"] >= settings.min_coverage and
                              metrics["continuity"] >= settings.min_continuity)
        score = metrics["score"] if clears_thresholds else 0.0

        out.append(SpeciesScore(label, Z, A, score, metrics["coverage"], metrics["mean_snr"],
                                 metrics["peak_snr"], continuity=metrics["continuity"]))

    out.sort(key=lambda d: d.score, reverse=True)
    for i, d in enumerate(out, start=1):
        d.rank = i
    return out
