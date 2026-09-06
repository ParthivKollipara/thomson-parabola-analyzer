"""
app_io.export
==============
V3. Publication-quality figure export.

Produces exactly the figures the V3 spec calls for:

    plot_preprocess          -- raw/contrast preview (unchanged from V2)
    plot_final_proton_fit    -- THE ONE final, user-facing proton result:
                                 image + fitted zero + final H+ curve only.
                                 NO ridge/refinement points are ever drawn
                                 here. Numerical results are placed
                                 top-left, the curve/marker legend
                                 top-right, and the two never overlap.
    plot_species_overlay     -- ranked species curves, each using its own
                                 SpeciesStyle (color/width/line-style/
                                 x-range crop/label position)
    plot_spectrum_and_scores -- energy spectrum + species ranking bars
    plot_zero_debug           -- zero-point ROI + detected centroid, for
                                 troubleshooting zero detection
    plot_search_diagnostic    -- DIAGNOSTIC ONLY: the physics-guided
                                 search's winning candidate curve, before
                                 the final robust fit. Filename is
                                 prefixed DIAGNOSTIC_ so it can never be
                                 mistaken for the final result, and it is
                                 never included in export_all_figures() --
                                 callers must request it explicitly.

For vector formats (PDF/SVG) the detector image itself is still rasterized
inside the figure (standard for image-plate data), but all lines, markers,
axis labels, legends, and text remain vector.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = "42"
mpl.rcParams["svg.fonttype"] = "none"

from core.curve_style import (
    clip_curve,
    label_text_for,
    resolve_label_anchor,
    resolve_species_style,
)
from core.image_processing import display_image, normalize01
from core.models import (
    AnalysisResult,
    GeometryParameters,
    SpeciesSettings,
    SpeciesStyle,
)
from core.physics import theoretical_curve_px


_MPL_LINESTYLE = {
    "solid": "-",
    "dashed": "--",
    "dotted": ":",
}


def species_color_map(settings: SpeciesSettings):
    """Auto palette, used as a fallback for any species without an
    explicit SpeciesStyle.color set."""
    cmap = plt.get_cmap(
        "tab20",
        max(len(settings.species_list), 1),
    )
    return {
        sp.label: cmap(i)
        for i, sp in enumerate(settings.species_list)
    }


def _style_for(
    label: str,
    settings: SpeciesSettings,
    auto_colors: dict,
    default_width=1.3,
    default_style="dashed",
) -> SpeciesStyle:
    return resolve_species_style(
        label,
        settings,
        auto_colors,
        default_width,
        default_style,
    )


def _savefig(
    fig,
    outdir,
    stem,
    suffix,
    fmt: str,
    dpi: int,
):
    out = Path(outdir) / f"{stem}_{suffix}.{fmt}"
    fig.savefig(
        out,
        dpi=dpi,
        bbox_inches="tight",
    )
    plt.close(fig)
    return out


def plot_preprocess(
    raw_gray,
    signal,
    result: AnalysisResult,
    outdir,
    fmt="png",
    dpi=180,
    cmap="inferno",
):
    stem = Path(result.filepath).stem

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(18, 7),
    )

    axes[0].imshow(
        normalize01(raw_gray),
        cmap="gray",
        origin="upper",
        aspect="auto",
    )

    axes[0].set_title(
        "Raw TIFF grayscale"
    )
    axes[0].set_xlabel("X pixel")
    axes[0].set_ylabel("Y pixel")

    proc, vmin, vmax = display_image(signal)

    ax = axes[1]

    ax.imshow(
        proc,
        cmap=cmap,
        origin="upper",
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_title(
        "Chosen polarity (bright = signal)"
    )
    ax.set_xlabel("X pixel")
    ax.set_ylabel("Y pixel")

    zp = result.zero_point

    ax.scatter(
        [zp.x],
        [zp.y],
        c="cyan",
        s=150,
        marker="+",
        linewidths=3,
        zorder=10,
    )

    ax.axvline(
        zp.search_x1,
        color="cyan",
        lw=0.8,
        ls="--",
        alpha=0.5,
    )

    ax.axvline(
        zp.search_x2,
        color="cyan",
        lw=0.8,
        ls="--",
        alpha=0.5,
    )

    ax.text(
        0.02,
        0.98,
        f"zero = ({zp.x:.1f}, {zp.y:.1f})\n"
        f"blob score = {zp.confidence:.3g}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        color="white",
        fontsize=8,
        bbox=dict(
            fc="#00000088",
            ec="none",
            pad=3,
        ),
    )

    fig.suptitle(
        stem,
        fontsize=12,
    )

    plt.tight_layout()

    return _savefig(
        fig,
        outdir,
        stem,
        "01_contrast",
        fmt,
        dpi,
    )


def plot_final_proton_fit(
    signal,
    result: AnalysisResult,
    species_settings: SpeciesSettings,
    outdir,
    fmt="png",
    dpi=300,
    cmap="inferno",
    geometry: Optional[GeometryParameters] = None,
):
    """
    THE final, user-facing proton result.

    No ridge/refinement points are displayed.

    The theoretical H+ curve is generated using the SAME
    GeometryParameters object used by the analysis whenever one
    is supplied by the caller. This prevents export from silently
    falling back to the dataclass defaults (for example B = 0.58 T).
    """

    stem = Path(result.filepath).stem

    fig, ax = plt.subplots(
        figsize=(14, 8.5)
    )

    proc, vmin, vmax = display_image(signal)

    ax.imshow(
        proc,
        cmap=cmap,
        origin="upper",
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
    )

    fit = result.fit

    zero_handle = ax.scatter(
        [fit.x0],
        [fit.y0],
        c="cyan",
        s=170,
        marker="+",
        linewidths=3,
        zorder=12,
    )

    # ---------------------------------------------------------
    # IMPORTANT:
    # Use the actual analysis geometry when supplied.
    # ---------------------------------------------------------

    geom = (
        geometry
        if geometry is not None
        else GeometryParameters()
    )

    x_curve, y_curve = theoretical_curve_px(
        signal.shape,
        (fit.x0, fit.y0),
        fit.E_field,
        fit.rotation_deg,
        1,
        1,
        geom,
        fit.direction or "RIGHT",
    )

    h_label = _h_plus_label(
        species_settings
    )

    auto_colors = species_color_map(
        species_settings
    )

    style = (
        _style_for(
            h_label,
            species_settings,
            auto_colors,
            default_width=2.8,
            default_style="solid",
        )
        if h_label
        else SpeciesStyle(
            color="#e9c341",
            line_style="solid",
            line_width=2.8,
        )
    )

    xc, yc = clip_curve(
        x_curve,
        y_curve,
        style.x_min,
        style.x_max,
    )

    curve_handle, = ax.plot(
        xc,
        yc,
        color=style.color,
        lw=style.line_width,
        ls=_MPL_LINESTYLE.get(
            style.line_style,
            "-",
        ),
        zorder=11,
    )

    ax.set_title(
        f"Final Proton (H⁺) Fit — {stem}"
    )

    ax.set_xlabel("X pixel")
    ax.set_ylabel("Y pixel")

    ax.set_xlim(
        0,
        signal.shape[1],
    )

    ax.set_ylim(
        signal.shape[0],
        0,
    )

    stats_text = (
        f"Direction = {fit.direction}\n"
        f"Rotation = {fit.rotation_deg:+.2f}°\n"
        f"RMS⊥ = {fit.residual_rms_px:.2f} px\n"
        f"N = {fit.n_points} pts\n"
        f"E = {fit.E_field:.3e} V/m\n"
        f"Search score = {fit.candidate_score:.3g}\n"
        f"Coverage = {fit.candidate_coverage:.2f}   "
        f"Continuity = {fit.candidate_continuity:.2f}"
    )

    ax.text(
        0.015,
        0.985,
        stats_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        color="white",
        fontsize=8.5,
        family="monospace",
        bbox=dict(
            fc="#00000090",
            ec=style.color,
            lw=0.8,
            pad=6,
        ),
    )

    legend = ax.legend(
        [zero_handle, curve_handle],
        ["Fitted zero", "Final proton fit"],
        loc="upper right",
        framealpha=0.65,
        facecolor="#000000",
        fontsize=9,
    )

    for text_ in legend.get_texts():
        text_.set_color("white")

    if style.label_visible:
        anchor = resolve_label_anchor(
            xc,
            yc,
            style,
            trace_direction=fit.direction or "RIGHT"
        )

        if anchor is not None:
            ax.annotate(
                label_text_for(
                    h_label or "H⁺",
                    style,
                ),
                xy=anchor,
                color=style.color,
                fontsize=9,
                fontweight="bold",
                bbox=dict(
                    fc="#00000060",
                    ec="none",
                    pad=1.5,
                ),
            )

    plt.tight_layout()

    return _savefig(
        fig,
        outdir,
        stem,
        "FINAL_proton_fit",
        fmt,
        dpi,
    )


def _h_plus_label(
    species_settings: SpeciesSettings,
) -> Optional[str]:
    for sp in species_settings.species_list:
        if sp.Z == 1 and sp.A == 1:
            return sp.label
    return None


def plot_zero_debug(
    signal,
    result: AnalysisResult,
    outdir,
    fmt="png",
    dpi=200,
    cmap="inferno",
):
    stem = Path(result.filepath).stem

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    proc, vmin, vmax = display_image(signal)

    ax.imshow(
        proc,
        cmap=cmap,
        origin="upper",
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
    )

    zp = result.zero_point

    rect = plt.Rectangle(
        (
            zp.search_x1,
            zp.search_y1,
        ),
        zp.search_x2 - zp.search_x1,
        zp.search_y2 - zp.search_y1,
        fill=False,
        ec="#3ad6d9",
        lw=1.5,
        ls="--",
    )

    ax.add_patch(rect)

    ax.scatter(
        [zp.x],
        [zp.y],
        c="#3ad6d9",
        s=150,
        marker="+",
        linewidths=2.5,
    )

    ax.text(
        zp.x + 8,
        zp.y - 8,
        f"({zp.x:.1f}, {zp.y:.1f})",
        color="#3ad6d9",
        fontsize=8,
    )

    ax.set_title(
        f"Zero-Point Detection Debug — {stem}"
    )

    ax.set_xlabel("X pixel")
    ax.set_ylabel("Y pixel")

    plt.tight_layout()

    return _savefig(
        fig,
        outdir,
        stem,
        "zero_debug",
        fmt,
        dpi,
    )


def plot_search_diagnostic(
    signal,
    result: AnalysisResult,
    outdir,
    fmt="png",
    dpi=200,
    cmap="inferno",
    geometry: Optional[GeometryParameters] = None,
):
    """
    DIAGNOSTIC ONLY -- the physics-guided search's winning candidate,
    before the final robust fit.

    The same configured geometry used by the analysis is used when
    reconstructing the diagnostic theoretical curve.
    """

    stem = Path(result.filepath).stem

    search = result.proton_search

    if search is None or not search.valid:
        return None

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    proc, vmin, vmax = display_image(signal)

    ax.imshow(
        proc,
        cmap=cmap,
        origin="upper",
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
    )

    # ---------------------------------------------------------
    # Use actual analysis geometry when supplied.
    # ---------------------------------------------------------

    geom = (
        geometry
        if geometry is not None
        else GeometryParameters()
    )

    x_curve, y_curve = theoretical_curve_px(
        signal.shape,
        (
            result.zero_point.x,
            result.zero_point.y,
        ),
        search.E_field_initial,
        search.rotation_initial_deg,
        1,
        1,
        geom,
        search.direction,
    )

    ax.plot(
        x_curve,
        y_curve,
        color="#4fb8e0",
        lw=1.5,
        ls="--",
        label="Search candidate (pre-fit)",
    )

    if len(search.x) > 0:
        ax.scatter(
            search.x,
            search.y,
            s=6,
            c="#e9c341",
            alpha=0.6,
            label="Refinement points",
        )

    ax.set_title(
        f"DIAGNOSTIC — Physics-Guided Search — {stem}"
    )

    ax.set_xlabel("X pixel")
    ax.set_ylabel("Y pixel")

    ax.text(
        0.015,
        0.985,
        f"dir={search.direction}  score={search.score:.3g}\n"
        f"coverage={search.coverage:.2f}  "
        f"continuity={search.continuity:.2f}\n"
        f"mean SNR={search.mean_snr:.2f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        color="white",
        fontsize=8,
        family="monospace",
        bbox=dict(
            fc="#00000090",
            ec="#4fb8e0",
            pad=4,
        ),
    )

    legend = ax.legend(
        loc="upper right",
        framealpha=0.6,
        facecolor="#000000",
        fontsize=8,
    )

    for text_ in legend.get_texts():
        text_.set_color("white")

    plt.tight_layout()

    return _savefig(
        fig,
        outdir,
        stem,
        "DIAGNOSTIC_search",
        fmt,
        dpi,
    )


def plot_species_overlay(
    signal,
    result: AnalysisResult,
    species_settings: SpeciesSettings,
    outdir,
    fmt="png",
    dpi=180,
    selected_labels: Optional[Set[str]] = None,
    cmap="inferno",
    geometry: Optional[GeometryParameters] = None,
):
    stem = Path(result.filepath).stem

    fig, ax = plt.subplots(
        figsize=(18, 9)
    )

    proc, vmin, vmax = display_image(signal)

    ax.imshow(
        proc,
        cmap=cmap,
        origin="upper",
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
    )

    fit = result.fit

    ax.scatter(
        [fit.x0],
        [fit.y0],
        c="cyan",
        s=160,
        marker="+",
        linewidths=3,
        zorder=12,
    )

    # ---------------------------------------------------------
    # Filter species according to the Species-tab selection.
    #
    # None preserves the previous behaviour: all analysed
    # species are shown.
    # ---------------------------------------------------------

    if selected_labels is not None:
        species_scores = [
            d
            for d in result.species_scores
            if d.label in selected_labels
        ]
    else:
        species_scores = result.species_scores

    # ---------------------------------------------------------
    # Use actual analysis geometry when supplied.
    # ---------------------------------------------------------

    geom = (
        geometry
        if geometry is not None
        else GeometryParameters()
    )

    auto_colors = species_color_map(
        species_settings
    )

    highlight = {
        d.label
        for d in species_scores[:3]
        if d.score > 0
    }

    for d in species_scores:

        x_curve, y_curve = theoretical_curve_px(
            signal.shape,
            (fit.x0, fit.y0),
            fit.E_field,
            fit.rotation_deg,
            d.Z,
            d.A,
            geom,
            fit.direction or "RIGHT",
        )

        if len(x_curve) < 5:
            continue

        default_width, default_style = (
            (3.0, "solid")
            if d.label in highlight
            else (1.2, "dashed")
        )

        style = _style_for(
            d.label,
            species_settings,
            auto_colors,
            default_width,
            default_style,
        )

        xc, yc = clip_curve(
            x_curve,
            y_curve,
            style.x_min,
            style.x_max,
        )

        if len(xc) < 2:
            continue

        alpha = (
            1.0
            if (
                d.label in highlight
                or species_settings.styles.get(d.label)
            )
            else 0.45
        )

        ax.plot(
            xc,
            yc,
            color=style.color,
            lw=style.line_width,
            ls=_MPL_LINESTYLE.get(
                style.line_style,
                "--",
            ),
            alpha=alpha,
        )

        if style.label_visible:
            anchor = resolve_label_anchor(
                xc,
                yc,
                style,
                trace_direction=fit.direction or "RIGHT"
            )

            if anchor is not None:
                ax.annotate(
                    
                    label_text_for(d.label, style),
                    xy=anchor,
                    color=style.color,
                    fontsize=7,
                    bbox=dict(
                        fc="#00000080",
                        ec="none",
                        pad=1.5,
                    ),
                )

    ax.set_title(
        f"Theoretical parabola overlay + ranked species — {stem}"
    )

    ax.set_xlabel("X pixel")
    ax.set_ylabel("Y pixel")

    top_n = min(
        8,
        len(species_scores),
    )

    text = "\n".join(
        f"{d.rank:>2}. "
        f"{d.label:<6} "
        f"SNR={d.mean_snr:.2f} "
        f"cov={d.coverage:.2f} "
        f"cont={d.continuity:.2f}"
        for d in species_scores[:top_n]
    )

    ax.text(
        0.99,
        0.02,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        color="white",
        bbox=dict(
            fc="#00000090",
            ec="none",
            pad=4,
        ),
    )

    plt.tight_layout()

    return _savefig(
        fig,
        outdir,
        stem,
        "03_species_overlay",
        fmt,
        dpi,
    )


def plot_spectrum_and_scores(
    result: AnalysisResult,
    species_settings: SpeciesSettings,
    outdir,
    fmt="png",
    dpi=180,
    energy_max_mev=80.0,
    selected_labels: Optional[Set[str]] = None,
):
    stem = Path(result.filepath).stem

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(18, 7),
    )

    spec = result.spectrum

    # ---------------------------------------------------------
    # Left panel: proton spectrum
    #
    # This is independent of species selection, so the H+
    # spectrum remains unchanged.
    # ---------------------------------------------------------

    ax = axes[0]

    if len(spec.energy_mev) > 0:

        ax.semilogy(
            spec.energy_mev,
            np.maximum(
                spec.psl_per_mev,
                1e-6,
            ),
            color="royalblue",
            lw=1.5,
            label="H⁺ spectrum",
        )

        ax.legend()

    else:

        ax.text(
            0.5,
            0.5,
            "No proton spectrum extracted",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
        )

    ax.set_title(
        "Proton energy spectrum"
    )

    ax.set_xlabel(
        "Kinetic energy (MeV)"
    )

    ax.set_ylabel(
        "PSL / MeV"
    )

    ax.set_xlim(
        0,
        energy_max_mev,
    )

    ax.grid(
        True,
        which="both",
        ls=":",
        alpha=0.35,
    )

    # ---------------------------------------------------------
    # Right panel: species ranking
    # ---------------------------------------------------------

    ax2 = axes[1]

    # Filter the species ranking using the Species-tab
    # selection, if one was supplied.

    if selected_labels is not None:
        species_scores = [
            d
            for d in result.species_scores
            if d.label in selected_labels
        ]
    else:
        species_scores = result.species_scores

    colors = species_color_map(
        species_settings
    )

    ranked = [
        d
        for d in species_scores
        if d.score > 0
    ][:10][::-1]

    if ranked:

        labels = [
            d.label
            for d in ranked
        ]

        scores = [
            d.score
            for d in ranked
        ]

        bar_colors = [
            species_settings.styles.get(
                d.label
            ).color
            if (
                species_settings.styles.get(
                    d.label
                )
                and species_settings.styles[d.label].color
            )
            else colors.get(
                d.label,
                "gray",
            )
            for d in ranked
        ]

        ax2.barh(
            labels,
            scores,
            color=bar_colors,
            alpha=0.85,
        )

        ax2.set_xlabel(
            "Mean SNR × coverage × continuity"
        )

        ax2.set_title(
            "Species ranking "
            "(significant detections only)"
        )

        ax2.grid(
            True,
            axis="x",
            ls=":",
            alpha=0.35,
        )

    else:

        ax2.text(
            0.5,
            0.5,
            "No species passed the significance threshold",
            ha="center",
            va="center",
            transform=ax2.transAxes,
            fontsize=10,
        )

    plt.tight_layout()

    return _savefig(
        fig,
        outdir,
        stem,
        "04_spectrum_scores",
        fmt,
        dpi,
    )


def export_all_figures(
    raw_gray,
    signal,
    result: AnalysisResult,
    species_settings: SpeciesSettings,
    outdir,
    fmt="png",
    dpi=300,
    energy_max_mev=80.0,
    selected_labels: Optional[Set[str]] = None,
    cmap="inferno",
    geometry: Optional[GeometryParameters] = None,
) -> Dict[str, Path]:
    """
    The FINAL/user-facing figure set.

    If selected_labels is provided, only those species are included in
    species-related exports.

    If selected_labels is None, behaviour is unchanged and all analysed
    species are exported.

    The geometry argument is forwarded unchanged to every
    geometry-dependent figure so exports reproduce the same physics
    used during analysis.

    Deliberately excludes plot_search_diagnostic() and plot_zero_debug().
    Those diagnostics are exported separately by the caller when requested.
    """

    return {
        "preprocess": plot_preprocess(
            raw_gray,
            signal,
            result,
            outdir,
            fmt,
            dpi,
            cmap=cmap,
        ),

        "final_proton_fit": plot_final_proton_fit(
            signal,
            result,
            species_settings,
            outdir,
            fmt,
            dpi,
            cmap=cmap,
            geometry=geometry,
        ),

        "species_overlay": plot_species_overlay(
            signal,
            result,
            species_settings,
            outdir,
            fmt,
            dpi,
            selected_labels=selected_labels,
            cmap=cmap,
            geometry=geometry,
        ),

        "spectrum_scores": plot_spectrum_and_scores(
            result,
            species_settings,
            outdir,
            fmt,
            dpi,
            energy_max_mev,
            selected_labels=selected_labels,
        ),
    }