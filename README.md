# Thomson Parabola Analyzer

A professional desktop application for automatic, physics-based analysis of
Image-Plate Thomson-Parabola (TP) spectrometer scans. It wraps the exact
scientific pipeline from the reference script (`fitting_v2.py`) in a
PySide6/pyqtgraph GUI, so a researcher can open a TIFF, draw a zero-point
ROI with the mouse, fit the proton parabola, rank ion species, extract the
energy spectrum, and export publication-quality results -- without editing
Python source per shot.

```
python main.py
```

---

## 1. Setup (Windows)

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Requires Python 3.10-3.12. On Linux/macOS the same steps work (drop the
`venv\Scripts\activate` line for `source venv/bin/activate`).

### Building a standalone .exe

```bat
build_windows.bat
```

This runs PyInstaller and produces
`dist\ThomsonParabolaAnalyzer\ThomsonParabolaAnalyzer.exe`, a folder you can
copy to a lab machine without a Python install.

---

## 2. Where your original code was integrated

Every function from `fitting_v2.py` was carried over **unchanged in its
math**, split into UI-independent modules under `core/`. Nothing in `core/`
imports Qt -- it is directly unit-testable and usable from a plain script.

| Reference script section | New module | Notes |
|---|---|---|
| `1. I/O AND PREPROCESSING` | `core/image_processing.py` | `to_gray_float`, `normalize01`, `choose_polarity`, `enhance_image`, `load_signal_image` -- byte-for-byte logic, `B_FIELD`/`GEOM_A`/etc. globals replaced by a `GeometryParameters` argument |
| `2. NOISE / BACKGROUND ESTIMATION` | `core/image_processing.py` | `estimate_background_sigma` |
| `3. PHYSICS MODEL` | `core/physics.py` | `energy_at_pixel`, `parabola_y_px`, `rotate_points_about`, `theoretical_curve_px`, `sanity_check_physics` -- every equation and constant copied verbatim |
| `4. AUTOMATIC ZERO-POINT DETECTION` | `core/zero_point.py` | `detect_zero_point` -- see "Known discrepancy #1" below |
| `5. SUB-PIXEL TRACE CENTERLINE EXTRACTION` | `core/ridge_detection.py` | `select_trace_component`, `extract_ridge_centerline`, including the automatic LEFT/RIGHT logic |
| `6. JOINT PHYSICS FIT` | `core/fitting.py` | `fit_proton_parabola` -- see "Known discrepancy #2" below |
| `7. SPECIES IDENTIFICATION` | `core/species.py` | `score_species_candidates` |
| `8. ENERGY SPECTRUM EXTRACTION` | `core/spectrum.py` | `extract_proton_spectrum` |
| `9. PLOTTING` | `app_io/export.py` | Same four figures (`_01_contrast`, `_02_zero_fit`, `_03_species_overlay`, `_04_spectrum_scores`), now with selectable PNG/PDF/SVG + DPI |
| `10. CSV WRITERS` | `app_io/csv_io.py` | Same three per-shot CSVs plus `combined_summary.csv` for batch runs |
| `11. MAIN PIPELINE` | `core/pipeline.py` | `AnalysisSession` (GUI drives one stage at a time) and `analyze_image()` (single-call, used by batch + validation) |

The GUI (`gui/`) never computes anything scientific itself -- every button
calls into `core/` and displays whatever comes back.

---

## 3. Known discrepancies between the reference script and its own comments

While reading `fitting_v2.py` line by line (per your instruction to follow
the *executed* code, not the comments), two places were found where the
module docstring/config describes behavior that is not what actually runs.
Both are preserved as the default (so results match the reference script),
and both are documented and isolated so you can review/enable them
deliberately.

### #1 -- Zero-point "blob detector" vs. what runs

The docstring above `detect_zero_point()` describes a shape-motivated blob
detector using `ZERO_THRESHOLD_PCTS` / `ZERO_MIN_BLOB_AREA_PX` and a
`circularity` score. The code that actually runs does something simpler:
Gaussian blur -> brightest pixel -> intensity-weighted centroid in a fixed
window. `circularity` is hard-coded to `1.0`. `core/zero_point.py`
reproduces exactly what runs; the unused threshold/area settings are kept
in `ZeroPointSettings` only so the parameter surface matches the reference
script's `USER CONFIG`.

### #2 -- "Joint fit of E-field, zero refinement, and rotation" vs. what runs

This is the more consequential one. The reference script's comments (and
its `FIT_ZERO_SEARCH_PX` / `ZERO_REFINE_PRIOR_SIGMA_PX` config values)
describe a fit that also refines the zero point with a Tikhonov-style
prior pulling it back toward the detected blob. Reading
`fit_proton_parabola()`'s actual body shows `xc, yc = x0_guess, y0_guess`
are closed-over constants -- `least_squares` only ever varies
`[E_field, theta_deg]`. The zero point used everywhere downstream (species
overlay, spectrum) is simply whatever `detect_zero_point()` returned,
never adjusted by the fit.

**Default behavior in this app** (`core/fitting.py`,
`refine_zero=False`) reproduces this exactly, so results match the
reference script.

**Optional opt-in** (`refine_zero=True`, exposed in the GUI as *"Also
refine zero point in fit (experimental, off by default)"* in the Basic
tab) actually implements what the comments describe: `dx0, dy0` are added
to the fit vector, bounded by `zero_search_px`, with the described prior.
This path is new, has no reference output to validate against (since the
reference script never runs it), and is off by default. Turn it on
deliberately and compare against Fit Diagnostics before trusting it for a
given dataset.

---

## 4. Intended workflow

1. **Open TIFF** (toolbar or `File > Open TIFF`)
2. Switch to **Zero ROI** mode in the toolbar, drag a rectangle over the
   undeflected beam spot. The rectangle stays visible, is draggable/
   resizable from its corner handles, and its `Xmin/Xmax/Ymin/Ymax` are
   written live into the Basic parameters tab and echoed in the status bar
   as you drag -- no manual coordinate typing required (though the fields
   remain editable if you prefer exact numbers).
3. **Detect Zero** -> cyan `+` marker appears, confidence shown in Results.
4. Choose trace direction (**AUTO** by default, or force **LEFT/RIGHT**),
   then **Detect Ridge**.
5. **Fit Proton Parabola** -> yellow theoretical curve overlaid, RMS/E/rotation
   shown in Results; open **Analysis > Fit Diagnostics** for a residual
   histogram and residual-vs-x plot.
6. **Detect / Rank Species** -> ranked table in the Species tab, with
   show/hide checkboxes driving the overlay curves on the image.
7. **Extract Energy Spectrum** -> interactive plot in the Spectrum tab
   (hover for energy/PSL readout, log/linear toggle).
8. **Export Results** (`Ctrl+E`) -> CSV + PNG/PDF/SVG figures + optional
   project file, to a folder of your choice.

**Batch processing** (`Tools > Batch Processing`) runs the identical
pipeline over a folder/file list on a background thread (never freezes the
UI) and writes the same per-shot CSVs plus a `combined_summary.csv`.

**Validation mode** (`Tools > Validate Against Reference Script`) loads a
`combined_summary.csv` that `fitting_v2.py`'s own `main()` already
produces, matches the row by filename, and shows a side-by-side percent
difference against the currently loaded shot's results in this app.

---

## 5. Project structure

```
thomson_parabola_analyzer/
  main.py                     entry point
  core/                       scientific backend (no Qt imports)
    models.py                 dataclasses: parameters + results
    image_processing.py       load / polarity / CLAHE-log display / noise sigma
    physics.py                constants, parabola equation, energy relation
    zero_point.py             automatic zero-point detection
    ridge_detection.py        trace component selection + ridge centerline
    fitting.py                nonlinear least-squares fit (+ discrepancy #2 fix, opt-in)
    species.py                SNR/coverage-based species ranking
    spectrum.py                energy spectrum extraction
    pipeline.py                AnalysisSession (stepwise) + analyze_image() (one-shot)
  gui/                        PySide6/pyqtgraph presentation layer
    main_window.py             wires everything to core.pipeline
    image_viewer.py            pan/zoom + ROI/point/line/angle interaction modes
    theme.py                    light (default) / dark stylesheet loader
    panels/                     parameters, results, species, spectrum, log, measurements
    dialogs/                    batch, export, fit diagnostics, validation
    widgets/                    collapsible box
  app_io/                     file I/O (named app_io, not io, to avoid shadowing stdlib)
    csv_io.py                   summary / species / spectrum / combined CSV writers
    export.py                   PNG/PDF/SVG figure export
    project_io.py                JSON project save/load
  workers/
    batch_worker.py             QThread-based batch runner (same core.pipeline call as single-shot)
  resources/styles/             light.qss (default), dark.qss
  tests/                       pytest suite (core + app_io + full GUI workflow, offscreen)
  requirements.txt
  build_windows.bat
```

---

## 6. Testing

```bash
pip install pytest
pytest tests/ -q
```

40 tests cover: physics equations (monotonicity, rotation, curvature),
zero-point detection accuracy on synthetic images, LEFT/RIGHT ridge
extraction, the fit (including the discrepancy #2 baseline-vs-opt-in
behavior), species ranking, spectrum extraction, CSV/figure/project I/O
round-trips, and full end-to-end GUI workflows (load -> zero -> ridge ->
fit -> species -> spectrum -> ROI sync -> theme switch -> crop -> project
save/load) driven headlessly via Qt's offscreen platform plugin, so they
also run in CI without a display.

Synthetic test images (`tests/synthetic_data.py`) are generated from the
same `core.physics.parabola_y_px` equation used by the analysis itself, so
tests can assert recovered parameters against a known ground truth.

---

## 7. Scope notes / deliberate design decisions

- **Display vs. science arrays are kept separate everywhere.** CLAHE/log
  enhancement (`enhance_image` / `display_image`) is used only for what you
  see; all detection/fitting/scoring always runs on the polarity-corrected
  `signal` array, exactly like the reference script.
- **Image rotation** is intentionally *not* exposed as an arbitrary/90°
  view transform. The reference script only ever adjusts orientation via
  `FLIP_VERTICAL`/`FLIP_HORIZONTAL` at load time (which this app exposes
  and applies through the same `core.image_processing` path, so results
  stay in the same pixel-coordinate frame as detection/fitting). A
  free-floating "rotate view" control would either desync image and
  overlays or silently change the science, so it was left out rather than
  bolted on unsafely.
- **Crop** *is* wired all the way through: drawing a Crop ROI and
  confirming re-slices both the raw and signal arrays used by the science
  pipeline (not just the display), and resets zero/ridge/fit/species/
  spectrum, since the pixel coordinate origin changed.
- **Theme:** light/white is the default per current preference; dark
  remains available from `View > Theme` and both the widget chrome and the
  pyqtgraph canvases (image viewer, spectrum plot, fit-diagnostics plots)
  switch together.
- **Manual ROI selection by mouse:** switching to "Zero ROI" mode and
  left-click-dragging on the image draws a rectangle; the software reads
  back its exact start (mouse-down) and end (mouse-up, or current position
  during the drag) X/Y pixel coordinates continuously
  (`InteractiveViewBox._handle_roi_drag` in `gui/image_viewer.py`) and
  writes them into the Xmin/Xmax/Ymin/Ymax fields as you drag, not only
  after release. The rectangle remains afterward with corner handles for
  further resizing, which also re-emits updated coordinates.
