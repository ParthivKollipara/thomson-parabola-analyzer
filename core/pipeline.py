"""
core.pipeline
=============
V3. Orchestration layer on top of the individual scientific stages.

V3 workflow (replaces V2's "detect ridge -> assume proton -> fit"):

    load_image()
    detect_zero()
    search_proton()   -- PHYSICS-GUIDED search selects the H+ candidate
                         (core.proton_search); NOT a brightness/component
                         based ridge-detection step. `self.ridge` is kept
                         only as an optional DEBUG view of the winning
                         candidate's refined points -- it is never what
                         decided which trace is the proton.
    run_fit()          -- final robust nonlinear fit (E, rotation, small
                         x0/y0 correction) seeded from the search result.
                         A failed/ungrounded fit is reported as failure,
                         never papered over with fabricated numbers.
    run_species()       -- species ranking from the FINAL fitted geometry
    run_spectrum()      -- energy spectrum from the FINAL fitted geometry

Two entry points are provided:

  * `AnalysisSession` -- stateful, step-by-step wrapper the GUI drives one
    button click at a time. Each step validates its prerequisite has
    already run and raises `AnalysisError` with a friendly message
    otherwise.

  * `analyze_image()` -- a single, non-interactive function that runs the
    entire V3 pipeline for one file end-to-end, used by batch processing.
    It is built by driving an `AnalysisSession` through all of its steps,
    so single-shot and batch analysis always share the exact same backend
    code path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from . import image_processing as ip
from .fitting import fit_final_proton
from .models import (
    AnalysisParameters, AnalysisResult, FitResult, ProtonSearchResult, RidgeResult,
    SpeciesScore, SpectrumResult, ZeroPointResult, default_parameters,
)
from .proton_search import search_proton_candidate
from .species import score_species_candidates
from .spectrum import extract_proton_spectrum
from .zero_point import detect_zero_point

LogFn = Optional[Callable[[str], None]]


class AnalysisError(Exception):
    """Raised for user-fixable analysis problems (empty ROI, no valid
    proton candidate, fit did not converge, ...). Never raised to paper
    over a real failure with fabricated results -- callers must stop and
    surface the message."""


@dataclass
class AnalysisSession:
    """Mutable per-shot analysis state, driven step by step by the GUI."""

    params: AnalysisParameters = field(default_factory=default_parameters)

    filepath: Optional[Path] = None
    raw_gray: Optional[np.ndarray] = None
    signal: Optional[np.ndarray] = None
    polarity_mode: str = "auto"
    background_sigma: float = 0.0

    zero_point: Optional[ZeroPointResult] = None
    proton_search: Optional[ProtonSearchResult] = None
    ridge: Optional[RidgeResult] = None   # V3: debug-only view of the search's refined points
    fit: Optional[FitResult] = None
    species_scores: List[SpeciesScore] = field(default_factory=list)
    spectrum: Optional[SpectrumResult] = None

    # ------------------------------------------------------------------
    def load_image(self, filepath) -> None:
        self.filepath = Path(filepath)
        try:
            self.raw_gray, self.signal, self.polarity_mode = ip.load_signal_image(
                self.filepath, self.params.flip_vertical, self.params.flip_horizontal,
                self.params.polarity_mode)
        except Exception as exc:
            raise AnalysisError(f"Could not load '{self.filepath.name}': {exc}") from exc
        self.background_sigma = ip.estimate_background_sigma(self.signal)
        self.zero_point = None
        self._reset_downstream("zero")

    def _reset_downstream(self, from_stage: str = "zero") -> None:
        """Clear every stage *after* `from_stage` (exclusive) so stale
        results can never be displayed/exported alongside a changed
        upstream input. `from_stage` itself is left untouched -- callers
        invoke this immediately after assigning that stage's own result."""
        order = ("zero", "search", "fit", "species", "spectrum")
        idx = order.index(from_stage)
        if idx <= order.index("search"):
            self.proton_search = None
            self.ridge = None
        if idx <= order.index("fit"):
            self.fit = None
        if idx <= order.index("species"):
            self.species_scores = []
        if idx <= order.index("spectrum"):
            self.spectrum = None

    # ------------------------------------------------------------------
    def detect_zero(self) -> ZeroPointResult:
        if self.signal is None:
            raise AnalysisError("Load an image before detecting the zero point.")
        self.zero_point = detect_zero_point(self.signal, self.params.zero_point)
        self._reset_downstream("search")
        return self.zero_point

    def set_manual_zero(self, x: float, y: float) -> ZeroPointResult:
        """Accept a directly user-entered / user-clicked zero point."""
        if self.signal is None:
            raise AnalysisError("Load an image first.")
        self.zero_point = ZeroPointResult(
            x=float(x), y=float(y), confidence=float("nan"), circularity=float("nan"),
            search_x1=self.params.zero_point.x_min, search_x2=self.params.zero_point.x_max,
            search_y1=self.params.zero_point.y_min, search_y2=self.params.zero_point.y_max,
        )
        self._reset_downstream("search")
        return self.zero_point

    # ------------------------------------------------------------------
    def search_proton(self, log: LogFn = None) -> ProtonSearchResult:
        """V3: physics-guided H+ candidate search. Replaces V2's
        `detect_ridge()` -- the proton trajectory is selected by comparing
        theoretical H+ curves to the image, never by connected-component
        brightness/length/intensity."""
        if self.zero_point is None:
            raise AnalysisError("Detect (or set) the zero point before searching for the proton.")
        if self.signal is None:
            raise AnalysisError("Load an image first.")

        self.proton_search = search_proton_candidate(
            self.signal, (self.zero_point.x, self.zero_point.y), self.params.geometry,
            self.params.proton_search, self.background_sigma, log=log)

        if not self.proton_search.valid:
            self._reset_downstream("fit")
            raise AnalysisError(
                "No scientifically valid proton (H+) trajectory was found. "
                + self.proton_search.reason)

        # Debug-only view of the winning candidate's refined points -- NOT
        # used to decide anything downstream; species/spectrum/fit use
        # self.proton_search directly.
        self.ridge = RidgeResult(x=self.proton_search.x, y=self.proton_search.y,
                                  weights=self.proton_search.weights,
                                  trace_direction=self.proton_search.direction)
        self._reset_downstream("fit")
        return self.proton_search

    # ------------------------------------------------------------------
    def run_fit(self) -> FitResult:
        if self.proton_search is None or not self.proton_search.valid:
            raise AnalysisError("Run the physics-guided proton search before fitting.")

        search = self.proton_search
        self.fit = fit_final_proton(
            search.x, search.y, search.weights, (self.zero_point.x, self.zero_point.y),
            self.params.geometry, self.params.fit, search.direction,
            min_points_for_fit=self.params.ridge.min_points_for_fit,
            e_initial_guess=search.E_field_initial, rotation_initial_deg=search.rotation_initial_deg)

        # Always attach the search's candidate metrics to the fit result so
        # the GUI/exports can show them together, whether or not the final
        # nonlinear refinement itself converged.
        self.fit.candidate_score = search.score
        self.fit.candidate_coverage = search.coverage
        self.fit.candidate_continuity = search.continuity
        self.fit.candidate_snr = search.mean_snr

        self.species_scores = []
        self.spectrum = None

        if not self.fit.success:
            # V3: do NOT fabricate a fallback E-field / pretend success.
            raise AnalysisError(
                "Proton fit failed / no scientifically valid proton result. "
                + (self.fit.failure_reason or "The nonlinear fit did not converge."))
        return self.fit

    # ------------------------------------------------------------------
    def run_species(self) -> List[SpeciesScore]:
        if self.fit is None or not self.fit.success:
            raise AnalysisError("A valid proton fit is required before ranking species.")
        self.species_scores = score_species_candidates(
            self.signal, (self.fit.x0, self.fit.y0), self.fit.E_field, self.fit.rotation_deg,
            self.background_sigma, self.params.geometry, self.params.species,
            self.fit.direction, self.params.spectrum.trace_width_px,
            self.params.spectrum.bg_offset_px)
        return self.species_scores

    def run_spectrum(self) -> SpectrumResult:
        if self.fit is None or not self.fit.success:
            raise AnalysisError("A valid proton fit is required before extracting the spectrum.")
        self.spectrum = extract_proton_spectrum(
            self.signal, (self.fit.x0, self.fit.y0), self.fit.E_field, self.fit.rotation_deg,
            self.fit.direction, self.params.geometry, self.params.spectrum)
        return self.spectrum

    # ------------------------------------------------------------------
    def to_result(self) -> AnalysisResult:
        if self.fit is None or not self.fit.success or self.zero_point is None:
            raise AnalysisError("Analysis is incomplete -- run all stages before exporting.")
        if self.spectrum is None:
            self.run_spectrum()
        if not self.species_scores:
            self.run_species()
        return AnalysisResult(
            filepath=str(self.filepath), polarity_mode=self.polarity_mode,
            background_sigma=self.background_sigma, zero_point=self.zero_point,
            ridge=self.ridge, fit=self.fit, species_scores=self.species_scores,
            spectrum=self.spectrum, proton_search=self.proton_search,
        )


def analyze_image(filepath, params: Optional[AnalysisParameters] = None,
                   log: LogFn = None) -> AnalysisResult:
    """Run the full V3 pipeline for one file end-to-end (used by batch
    processing). Raises AnalysisError (caught by callers, e.g.
    workers.batch_worker) if no valid proton result can be established --
    never returns a fabricated/fallback result."""
    session = AnalysisSession(params=params or default_parameters())
    session.load_image(filepath)
    session.detect_zero()
    session.search_proton(log=log)
    session.run_fit()
    session.run_species()
    session.run_spectrum()
    return session.to_result()
