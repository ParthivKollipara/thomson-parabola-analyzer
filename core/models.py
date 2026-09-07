"""
core.models
===========
Typed data models (dataclasses) for analysis parameters and results.

These mirror, one-to-one, the USER CONFIG section and the result values
produced by the reference script (fitting_v2.py). Splitting them out here
means:

  * the GUI can edit them through normal widgets (spin boxes, checkboxes...)
  * they can be serialized to/from JSON for project save/load
  * the scientific core (core/*.py) takes them as plain function arguments
    instead of reading module-level globals, which is what made the
    original script "one shot at a time" (globals had to be hand-edited
    for every new TIFF).

No numeric default below was changed from the reference script.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
import numpy as np


# =============================================================================
# Geometry / physical constants
# =============================================================================

@dataclass
class GeometryParameters:
    """Spectrometer geometry. Defaults copied verbatim from fitting_v2.py."""
    b_field: float = 0.58                  # Tesla
    plate_length: float = 0.200            # m (electric plates)
    post_plate_distance: float = 0.010     # m (plates -> detector, electric branch)
    magnet_length: float = 0.100           # m
    post_magnet_distance: float = 0.220    # m (gap + capacitor + detector, magnetic branch)
    pixel_size: float = 50e-6              # m / pixel (scanner)

    @property
    def geom_a(self) -> float:
        """Electric-deflection geometry factor (was GEOM_A)."""
        return self.plate_length * (self.plate_length / 2.0 + self.post_plate_distance)

    @property
    def geom_b(self) -> float:
        """Magnetic-deflection geometry factor (was GEOM_B)."""
        return self.magnet_length * (self.magnet_length / 2.0 + self.post_magnet_distance)


# =============================================================================
# Zero point search
# =============================================================================

@dataclass
class ZeroPointSettings:
    use_manual_roi: bool = True
    x_min: int = 310
    x_max: int = 360
    y_min: int = 550
    y_max: int = 600
    search_x_frac: Tuple[float, float] = (0.00, 0.20)
    search_y_frac: Tuple[float, float] = (0.00, 0.50)
    gaussian_sigma: float = 2.0            # blur sigma before peak search
    half_window: int = 10                  # centroid window half-size (px)
    # Kept for parity with the reference script's blob-detector config.
    # Not used by the (peak+centroid) algorithm actually executed there,
    # see core/zero_point.py module docstring.
    threshold_pcts: Tuple[float, ...] = (99.7, 99.5, 99.0, 98.0, 97.0, 95.0)
    min_blob_area_px: int = 6


# =============================================================================
# Ridge / trace extraction
# =============================================================================

@dataclass
class RidgeSettings:
    trace_threshold_pct: float = 92.0
    trace_zero_proximity_px: float = 120.0     # documented in reference script; see note below
    trace_direction: str = "AUTO"              # "AUTO" | "LEFT" | "RIGHT"
    x_margin: int = 25
    column_local_halfpad: int = 4
    min_points_for_fit: int = 15
    min_component_area: int = 20


# =============================================================================
# Fit
# =============================================================================

@dataclass
class FitSettings:
    e_field_initial_guess: float = 1.0e5       # V/m
    e_field_bounds: Tuple[float, float] = (1e3, 1e8)   # V/m
    rotation_max_deg: float = 6.0
    zero_search_px: float = 60.0               # only used if refine_zero=True (see fitting.py)
    zero_refine_prior_sigma_px: float = 8.0     # only used if refine_zero=True
    loss: str = "soft_l1"
    f_scale: float = 2.0
    max_nfev: int = 20000
    mode: str = "optimize_e"            # "optimize_e" | "fixed_e"
    fixed_e_field_value: float = 1.0e5  # V/m, used only when mode == "fixed_e"


# =============================================================================
# Spectrum
# =============================================================================

@dataclass
class SpectrumSettings:
    trace_width_px: int = 11
    bg_offset_px: int = 40
    energy_max_mev: float = 80.0


# =============================================================================
# Species
# =============================================================================

@dataclass
class SpeciesStyle:
    """Per-species CURVE DISPLAY settings -- entirely separate from
    identification (Z/A) or scoring. Keyed by species label (including the
    "H+" proton curve itself, so the same style editor controls the final
    proton fit's appearance too).

    x_min / x_max let the user crop the drawn/exported curve to only the
    experimentally relevant pixel-X range, instead of the full theoretical
    curve spanning the whole image. `None` means "use the full range
    visible in the image" (the default, and what you see the first time a
    curve is drawn, before narrowing it down).

    Label position: by default the label is placed at the right-most end
    of the (possibly cropped) visible curve, just above it. Setting
    `auto_label_position=False` lets the user pin an exact pixel position
    instead (`label_x`, `label_y`); `label_dx`/`label_dy` are small pixel
    nudges applied on top of the auto position when auto positioning is
    still on, for quick fine-tuning without switching to manual mode.
    """
    color: str = ""                      # "" = auto-assigned from the palette
    line_style: str = "solid"            # "solid" | "dashed" | "dotted"
    line_width: float = 1.5

    x_min: Optional[float] = None        # px; None = full available range
    x_max: Optional[float] = None        # px; None = full available range

    label_text: str = ""                 # "" = use the species label as-is
    label_visible: bool = True
    auto_label_position: bool = True
    label_dx: float = 6.0                # px nudge applied to the auto anchor
    label_dy: float = -10.0              # px nudge (negative = visually above)
    label_x: float = 0.0                 # used only when auto_label_position=False
    label_y: float = 0.0                 # used only when auto_label_position=False


@dataclass
class IonSpecies:
    label: str
    Z: int
    A: int


DEFAULT_ION_SPECIES: List[IonSpecies] = [
    IonSpecies("H\u207a", 1, 1),
    IonSpecies("B\u00b2\u207a", 2, 10),
    IonSpecies("B\u00b3\u207a", 3, 10),
    IonSpecies("B\u2074\u207a", 4, 10),
    IonSpecies("B\u2075\u207a", 5, 10),
    IonSpecies("C\u00b3\u207a", 3, 12),
    IonSpecies("C\u2074\u207a", 4, 12),
    IonSpecies("C\u2075\u207a", 5, 12),
    IonSpecies("C\u2076\u207a", 6, 12),
    IonSpecies("O\u2075\u207a", 5, 16),
    IonSpecies("O\u2076\u207a", 6, 16),
    IonSpecies("O\u2077\u207a", 7, 16),
    IonSpecies("O\u2078\u207a", 8, 16),
    IonSpecies("Al\u00b9\u207a", 1, 27),
    IonSpecies("Al\u00b2\u207a", 2, 27),
    IonSpecies("Al\u00b3\u207a", 3, 27),
]


@dataclass
class SpeciesSettings:
    min_coverage: float = 0.15
    min_continuity: float = 0.15
    snr_threshold: float = 3.0
    species_list: List[IonSpecies] = field(default_factory=lambda: list(DEFAULT_ION_SPECIES))
    styles: Dict[str, SpeciesStyle] = field(default_factory=dict)   # keyed by species label


# =============================================================================
# Top level parameter bundle
# =============================================================================

@dataclass
class AnalysisParameters:
    geometry: GeometryParameters = field(default_factory=GeometryParameters)
    zero_point: ZeroPointSettings = field(default_factory=ZeroPointSettings)
    ridge: RidgeSettings = field(default_factory=RidgeSettings)
    proton_search: ProtonSearchSettings = field(default_factory=lambda: ProtonSearchSettings())
    fit: FitSettings = field(default_factory=FitSettings)
    spectrum: SpectrumSettings = field(default_factory=SpectrumSettings)
    species: SpeciesSettings = field(default_factory=SpeciesSettings)
    polarity_mode: str = "auto"        # "auto" | "normal" | "invert"
    flip_vertical: bool = False
    flip_horizontal: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def default_parameters() -> AnalysisParameters:
    return AnalysisParameters()


# =============================================================================
# V3: physics-guided proton search
# =============================================================================

@dataclass
class ProtonSearchSettings:
    """Search grid + acceptance thresholds for the V3 physics-guided H+
    candidate search (core.proton_search). The proton trajectory is
    selected by comparing theoretical H+ curves to the image -- never by
    picking the brightest/longest image component."""
    e_search_min: float = 1.0e4          # V/m, coarse grid lower bound
    e_search_max: float = 1.0e7          # V/m, coarse grid upper bound
    e_search_steps: int = 25             # log-spaced coarse grid points
    rotation_search_max_deg: float = 6.0
    rotation_search_steps: int = 9
    local_refine_steps: int = 9          # finer 2nd-pass grid around the coarse winner

    analysis_width_px: int = 11          # perpendicular sampling half-width, px
    bg_offset_px: int = 40
    snr_threshold: float = 3.0
    min_coverage: float = 0.25
    min_continuity: float = 0.15

    refine_enabled: bool = True          # sub-pixel local centroid refinement
    refine_half_window_px: int = 8       # refinement is ALONG the winning curve only
    mode: str = "optimize_e"            # "optimize_e" | "fixed_e"
    fixed_e_field_value: float = 1.0e5  # V/m, used only when mode == "fixed_e"

@dataclass
class ProtonSearchResult:
    """Outcome of the physics-guided search: which H+ hypothesis won, how
    well it matched the image, and the (optionally refined) points handed
    to the final nonlinear fit as its data + initial guess."""
    direction: str
    E_field_initial: float
    rotation_initial_deg: float
    score: float
    coverage: float
    continuity: float
    mean_snr: float
    x: np.ndarray
    y: np.ndarray
    weights: np.ndarray
    valid: bool
    reason: str = ""


# =============================================================================
# Results
# =============================================================================

@dataclass
class ZeroPointResult:
    x: float
    y: float
    confidence: float
    circularity: float
    search_x1: int
    search_x2: int
    search_y1: int
    search_y2: int


@dataclass
class RidgeResult:
    x: np.ndarray
    y: np.ndarray
    weights: np.ndarray
    trace_direction: Optional[str]
    component_mask: Optional[np.ndarray] = None

    def __len__(self):
        return len(self.x)


@dataclass
class FitResult:
    E_field: float
    x0: float
    y0: float
    rotation_deg: float
    success: bool
    n_points: int
    residual_rms_px: float = float("nan")   # V3: this is now the PERPENDICULAR RMS residual
    refine_zero: bool = True                # V3: small x0/y0 correction is fit by default
    direction: str = ""
    candidate_score: float = float("nan")
    candidate_coverage: float = float("nan")
    candidate_continuity: float = float("nan")
    candidate_snr: float = float("nan")
    failure_reason: str = ""


@dataclass
class SpeciesScore:
    label: str
    Z: int
    A: int
    score: float
    coverage: float
    mean_snr: float
    peak_snr: float
    rank: int = 0
    continuity: float = 0.0


@dataclass
class SpectrumResult:
    energy_mev: np.ndarray
    psl_per_mev: np.ndarray
    psl_raw: np.ndarray
    e_min: float
    e_max: float
    e_peak: float


@dataclass
class AnalysisResult:
    filepath: str
    polarity_mode: str
    background_sigma: float
    zero_point: ZeroPointResult
    ridge: RidgeResult
    fit: FitResult
    species_scores: List[SpeciesScore]
    spectrum: SpectrumResult
    proton_search: Optional[ProtonSearchResult] = None
