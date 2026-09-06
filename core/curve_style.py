"""
core.curve_style
==================
Shared resolution of per-species curve DISPLAY settings (`SpeciesStyle`):

  * crops a theoretical curve to the user-chosen pixel-X range, so a
    species' overlay only spans the experimentally relevant region
    instead of stretching across the whole image
  * resolves the label anchor point -- by default the right-most end of
    the (possibly cropped) visible curve, nudged just above it; or an
    exact user-pinned pixel position if auto-positioning is turned off

Used identically by the live GUI overlay (gui/main_window.py) and by
exported figures (app_io/export.py), so what is shown in the app is
exactly what gets exported.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .models import SpeciesSettings, SpeciesStyle


def resolve_species_style(label: str, settings: SpeciesSettings, auto_colors: dict,
                           default_width: float = 1.3, default_style: str = "dashed"
                           ) -> SpeciesStyle:
    """Merge a species' saved SpeciesStyle (if any) with sensible per-context
    defaults (e.g. the proton curve defaults to thicker/solid, other species
    default to thin/dashed) and an auto-assigned color when the user hasn't
    picked one. Shared by the live GUI overlay (gui/main_window.py) and by
    exported figures (app_io/export.py) so both always resolve to the exact
    same appearance for a given species."""
    style = settings.styles.get(label)
    if style is None:
        style = SpeciesStyle(color="", line_style=default_style, line_width=default_width)
    if not style.color:
        style = SpeciesStyle(**{**style.__dict__, "color": auto_colors.get(label, "#ffffff")})
    return style


def clip_curve(x_curve: np.ndarray, y_curve: np.ndarray, x_min: Optional[float],
                x_max: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Crop a theoretical curve to [x_min, x_max] in pixel-X. Either bound
    may be None to mean "no crop on that side" (the default -- full
    available range, exactly what you see the first time a curve is
    drawn before narrowing it down)."""
    x_curve = np.asarray(x_curve)
    y_curve = np.asarray(y_curve)
    if len(x_curve) == 0:
        return x_curve, y_curve
    mask = np.ones_like(x_curve, dtype=bool)
    if x_min is not None:
        mask &= x_curve >= x_min
    if x_max is not None:
        mask &= x_curve <= x_max
    return x_curve[mask], y_curve[mask]


def resolve_label_anchor(xc: np.ndarray, yc: np.ndarray, style: SpeciesStyle,
                          trace_direction: str = "RIGHT"):
    """Anchor point for a curve's label.

    Manual mode (auto_label_position=False): the user's explicit
    (label_x, label_y), unchanged regardless of direction.

    Auto mode: defaults to the FAR end of the curve relative to the zero
    point -- the right-most point for a RIGHT-going curve, the left-most
    point for a LEFT-going curve -- instead of always picking the array's
    last element (which, since curve arrays are always stored in
    ascending-x order regardless of direction, previously meant "far end"
    for RIGHT curves but "near end, right next to the zero point" for
    LEFT curves -- i.e. LEFT curves always got right-side labels).

    label_dx is interpreted as a magnitude "push further away from the
    zero point along the curve", so a positive label_dx still visually
    pushes the label outward (leftward for LEFT curves, rightward for
    RIGHT curves) without the user needing to flip its sign themselves.
    """
    if len(xc) == 0:
        return None
    if not style.auto_label_position:
        return (style.label_x, style.label_y)

    if trace_direction == "LEFT":
        anchor_x, anchor_y = float(xc[0]), float(yc[0])
        dx_signed = -abs(style.label_dx)
    else:
        anchor_x, anchor_y = float(xc[-1]), float(yc[-1])
        dx_signed = abs(style.label_dx)

    return (anchor_x + dx_signed, anchor_y + style.label_dy)


def label_text_for(label: str, style: SpeciesStyle) -> str:
    return style.label_text if style.label_text else label
