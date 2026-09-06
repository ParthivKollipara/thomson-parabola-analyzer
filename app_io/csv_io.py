"""
io.csv_io
=========
CSV output writers.

Faithful port of section "10. CSV WRITERS" of fitting_v2.py,
adapted to read from the AnalysisResult dataclass instead of
loose local variables.

Species-related CSV export can optionally be restricted to the
species selected/visible in the GUI Species tab.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional, Set

from core.models import AnalysisResult


def save_summary_csv(
    result: AnalysisResult,
    outdir,
) -> Path:
    """
    Save the main analysis summary.

    This CSV is NOT filtered by Species-tab selection because it contains
    the overall result of the analysis, including the fitted proton
    parameters and the top species.
    """
    stem = Path(result.filepath).stem
    out = Path(outdir) / f"{stem}_summary.csv"

    top = next(
        (
            d
            for d in result.species_scores
            if d.score > 0
        ),
        None,
    )

    fit = result.fit
    zp = result.zero_point
    spec = result.spectrum

    with open(
        out,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "Parameter",
            "Value",
            "Unit",
        ])

        w.writerow([
            "File",
            Path(result.filepath).name,
            "",
        ])

        w.writerow([
            "Polarity",
            result.polarity_mode,
            "",
        ])

        w.writerow([
            "Zero X (initial detector)",
            f"{zp.x:.2f}",
            "px",
        ])

        w.writerow([
            "Zero Y (initial detector)",
            f"{zp.y:.2f}",
            "px",
        ])

        w.writerow([
            "Zero X (fit-used)",
            f"{fit.x0:.2f}",
            "px",
        ])

        w.writerow([
            "Zero Y (fit-used)",
            f"{fit.y0:.2f}",
            "px",
        ])

        w.writerow([
            "Direction",
            fit.direction,
            "",
        ])

        w.writerow([
            "Rotation angle",
            f"{fit.rotation_deg:.3f}",
            "deg",
        ])

        w.writerow([
            "Fit RMS perpendicular residual",
            f"{fit.residual_rms_px:.3f}",
            "px",
        ])

        w.writerow([
            "Fit converged",
            str(fit.success),
            "",
        ])

        w.writerow([
            "E_field_fit",
            f"{fit.E_field:.6e}",
            "V/m",
        ])

        w.writerow([
            "Fitted points (N)",
            str(fit.n_points),
            "",
        ])

        w.writerow([
            "Candidate search score",
            f"{fit.candidate_score:.4g}",
            "",
        ])

        w.writerow([
            "Candidate coverage",
            f"{fit.candidate_coverage:.4f}",
            "",
        ])

        w.writerow([
            "Candidate continuity",
            f"{fit.candidate_continuity:.4f}",
            "",
        ])

        w.writerow([
            "Candidate mean SNR",
            f"{fit.candidate_snr:.4f}",
            "",
        ])

        w.writerow([
            "Background sigma",
            f"{result.background_sigma:.4f}",
            "counts",
        ])

        w.writerow([
            "Minimum detected proton energy",
            f"{spec.e_min:.6f}",
            "MeV",
        ])

        w.writerow([
            "Maximum detected proton energy",
            f"{spec.e_max:.6f}",
            "MeV",
        ])

        w.writerow([
            "Peak proton energy",
            f"{spec.e_peak:.6f}",
            "MeV",
        ])

        w.writerow([])

        w.writerow([
            "Top species",
            "Score",
            "Rank",
        ])

        if top is not None:
            w.writerow([
                top.label,
                f"{top.score:.6g}",
                top.rank,
            ])

    return out


def save_species_scores_csv(
    result: AnalysisResult,
    outdir,
    selected_labels: Optional[Set[str]] = None,
) -> Path:
    """
    Save species scores.

    Parameters
    ----------
    selected_labels:
        Species labels currently selected/visible in the GUI Species tab.

        If None:
            Preserve previous behaviour and export all analysed species.

        If a set is supplied:
            Export only species whose labels are in selected_labels.
    """

    stem = Path(result.filepath).stem
    out = Path(outdir) / f"{stem}_species_scores.csv"

    # ---------------------------------------------------------
    # Respect Species-tab selection.
    # ---------------------------------------------------------

    if selected_labels is not None:
        species_scores = [
            d
            for d in result.species_scores
            if d.label in selected_labels
        ]
    else:
        species_scores = result.species_scores

    with open(
        out,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "rank",
            "label",
            "Z",
            "A",
            "score",
            "coverage",
            "continuity",
            "mean_snr",
            "peak_snr",
        ])

        for d in species_scores:

            w.writerow([
                d.rank,
                d.label,
                d.Z,
                d.A,
                f"{d.score:.6g}",
                f"{d.coverage:.4f}",
                f"{d.continuity:.4f}",
                f"{d.mean_snr:.4f}",
                f"{d.peak_snr:.4f}",
            ])

    return out


def save_spectrum_csv(
    result: AnalysisResult,
    outdir,
) -> Path:
    """
    Save the proton energy spectrum.

    Species-tab selection does not affect this CSV because it is specifically
    the proton spectrum.
    """
    stem = Path(result.filepath).stem
    out = Path(outdir) / f"{stem}_proton_spectrum.csv"

    with open(
        out,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "Energy_MeV",
            "PSL_per_MeV",
            "PSL_raw_pixel",
        ])

        for e, p1, p2 in zip(
            result.spectrum.energy_mev,
            result.spectrum.psl_per_mev,
            result.spectrum.psl_raw,
        ):

            w.writerow([
                f"{e:.6f}",
                f"{p1:.8e}",
                f"{p2:.8e}",
            ])

    return out


def save_all_csv(
    result: AnalysisResult,
    outdir,
    selected_labels: Optional[Set[str]] = None,
):
    """
    Save all per-shot CSV outputs.

    selected_labels is passed only to the species-score CSV.
    Summary and proton-spectrum CSVs remain unchanged.
    """

    return {
        "summary": save_summary_csv(
            result,
            outdir,
        ),

        "species": save_species_scores_csv(
            result,
            outdir,
            selected_labels=selected_labels,
        ),

        "spectrum": save_spectrum_csv(
            result,
            outdir,
        ),
    }


def save_combined_batch_csv(
    results,
    outdir,
) -> Path:
    """
    Aggregate one row per file across a batch run
    (mirrors combined_summary.csv).

    This batch summary is intentionally NOT filtered by the
    Species-tab selection of an individual shot.
    """
    out = Path(outdir) / "combined_summary.csv"

    with open(
        out,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as fp:

        w = csv.writer(fp)

        w.writerow([
            "file",
            "polarity",
            "direction",
            "zero_x_px",
            "zero_y_px",
            "rotation_deg",
            "E_fit_V_per_m",
            "fit_rms_perp_px",
            "candidate_score",
            "candidate_coverage",
            "candidate_continuity",
            "E_min_MeV",
            "E_max_MeV",
            "E_peak_MeV",
            "top_species",
            "top_score",
        ])

        for r in results:

            top = next(
                (
                    d
                    for d in r.species_scores
                    if d.score > 0
                ),
                None,
            )

            w.writerow([
                Path(r.filepath).name,
                r.polarity_mode,
                r.fit.direction,
                f"{r.fit.x0:.2f}",
                f"{r.fit.y0:.2f}",
                f"{r.fit.rotation_deg:.3f}",
                f"{r.fit.E_field:.8e}",
                f"{r.fit.residual_rms_px:.3f}",
                f"{r.fit.candidate_score:.4g}",
                f"{r.fit.candidate_coverage:.4f}",
                f"{r.fit.candidate_continuity:.4f}",
                f"{r.spectrum.e_min:.6f}",
                f"{r.spectrum.e_max:.6f}",
                f"{r.spectrum.e_peak:.6f}",
                top.label if top else "N/A",
                f"{top.score:.6g}" if top else "0",
            ])

    return out
