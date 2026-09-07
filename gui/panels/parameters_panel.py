"""
gui.panels.parameters_panel
=============================
Editable parameter surface for AnalysisParameters, split into a "Basic"
tab (the handful of controls a normal user touches per shot) and an
"Advanced" tab (full access to every algorithm parameter, grouped into
collapsible sections), per project spec item 27.

Design: this widget does NOT maintain a live two-way binding to a
dataclass. Instead:

    * `set_parameters(params)` pushes a dataclass into every widget
      (used on project load / reset-to-defaults / undo)
    * `get_parameters()` reads every widget back into a fresh
      `AnalysisParameters` (called by the main window immediately before
      each analysis stage runs)

This pull-based approach avoids a large tangle of per-field change
signals while still keeping the GUI and the dataclass consistent, and
keeps all physical values visibly labeled with units at all times (spec
item 10).
"""
from __future__ import annotations

from copy import deepcopy
from typing import List

from PySide6 import QtCore, QtWidgets

from core.models import (
    AnalysisParameters, FitSettings, GeometryParameters, IonSpecies, ProtonSearchSettings,
    RidgeSettings, SpeciesSettings, SpeciesStyle, SpectrumSettings, ZeroPointSettings,
    DEFAULT_ION_SPECIES, default_parameters,
)
from gui.widgets.collapsible_box import CollapsibleBox


def _dspin(lo, hi, decimals, step, value, suffix="", parent=None) -> QtWidgets.QDoubleSpinBox:
    sb = QtWidgets.QDoubleSpinBox(parent)
    sb.setRange(lo, hi)
    sb.setDecimals(decimals)
    sb.setSingleStep(step)
    sb.setValue(value)
    if suffix:
        sb.setSuffix(" " + suffix)
    sb.setButtonSymbols(QtWidgets.QAbstractSpinBox.UpDownArrows)
    return sb


def _ispin(lo, hi, value, suffix="", parent=None) -> QtWidgets.QSpinBox:
    sb = QtWidgets.QSpinBox(parent)
    sb.setRange(lo, hi)
    sb.setValue(value)
    if suffix:
        sb.setSuffix(" " + suffix)
    return sb


def _row(label_text, widget) -> QtWidgets.QWidget:
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 2, 0, 2)
    label = QtWidgets.QLabel(label_text)
    label.setMinimumWidth(150)
    lay.addWidget(label)
    lay.addWidget(widget, 1)
    return w


class ParametersPanel(QtWidgets.QWidget):

    requestDetectZero = QtCore.Signal()
    requestSearchProton = QtCore.Signal()
    requestFit = QtCore.Signal()
    requestSpecies = QtCore.Signal()
    requestSpectrum = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._species_rows: List[dict] = []
        self._species_styles: dict = {}   # V3: label -> SpeciesStyle, survives get_parameters() pulls

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        self.tabs = QtWidgets.QTabWidget()
        outer.addWidget(self.tabs)

        self._build_basic_tab()
        self._build_advanced_tab()

        self.set_parameters(default_parameters())

    # =====================================================================
    # BASIC TAB
    # =====================================================================
    def _build_basic_tab(self):
        basic = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(basic)
        v.setAlignment(QtCore.Qt.AlignTop)

        # --- orientation / polarity ---
        grp_img = QtWidgets.QGroupBox("Image")
        gv = QtWidgets.QVBoxLayout(grp_img)
        self.polarity_combo = QtWidgets.QComboBox()
        self.polarity_combo.addItems(["auto", "normal", "invert"])
        gv.addWidget(_row("Polarity mode", self.polarity_combo))
        self.flip_v_check = QtWidgets.QCheckBox("Flip vertical")
        self.flip_h_check = QtWidgets.QCheckBox("Flip horizontal")
        gv.addWidget(self.flip_v_check)
        gv.addWidget(self.flip_h_check)
        v.addWidget(grp_img)

        # --- zero point ROI ---
        grp_zero = QtWidgets.QGroupBox("Zero-Point ROI")
        zv = QtWidgets.QVBoxLayout(grp_zero)
        self.zero_manual_check = QtWidgets.QCheckBox("Use manual ROI (pixels)")
        self.zero_manual_check.setChecked(True)
        zv.addWidget(self.zero_manual_check)

        self.zero_xmin = _ispin(0, 100000, 310, "px")
        self.zero_xmax = _ispin(0, 100000, 360, "px")
        self.zero_ymin = _ispin(0, 100000, 550, "px")
        self.zero_ymax = _ispin(0, 100000, 600, "px")
        zv.addWidget(_row("X min", self.zero_xmin))
        zv.addWidget(_row("X max", self.zero_xmax))
        zv.addWidget(_row("Y min", self.zero_ymin))
        zv.addWidget(_row("Y max", self.zero_ymax))

        hint = QtWidgets.QLabel("Tip: draw the ROI directly on the image using the "
                                 "\u201cZero ROI\u201d tool -- these fields update automatically.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#6f7c91; font-size: 11px;")
        zv.addWidget(hint)

        btn_row = QtWidgets.QHBoxLayout()
        self.detect_zero_btn = QtWidgets.QPushButton("Detect Zero")
        self.detect_zero_btn.setObjectName("primaryAction")
        self.reset_roi_btn = QtWidgets.QPushButton("Reset ROI")
        btn_row.addWidget(self.detect_zero_btn)
        btn_row.addWidget(self.reset_roi_btn)
        zv.addLayout(btn_row)
        v.addWidget(grp_zero)

        # --- physics-guided proton search ---
        grp_ridge = QtWidgets.QGroupBox("Physics-Guided Proton Search (V3)")
        rv = QtWidgets.QVBoxLayout(grp_ridge)
        self.trace_direction_combo = QtWidgets.QComboBox()
        self.trace_direction_combo.addItems(["AUTO", "LEFT", "RIGHT"])
        self.trace_direction_combo.setToolTip(
            "AUTO lets the physics search compare BOTH directions and pick "
            "whichever H+ hypothesis matches the image best. Forcing LEFT/RIGHT "
            "restricts the search to that side only.")
        rv.addWidget(_row("Direction", self.trace_direction_combo))
        note = QtWidgets.QLabel(
            "The proton trajectory is found by comparing theoretical H\u207a curves "
            "directly against the image (SNR / coverage / continuity) -- never by "
            "picking the brightest or longest trace in the image.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#6f7c91; font-size: 11px;")
        rv.addWidget(note)
        self.search_proton_btn = QtWidgets.QPushButton("Search Proton (Physics-Guided)")
        self.search_proton_btn.setObjectName("primaryAction")
        rv.addWidget(self.search_proton_btn)
        v.addWidget(grp_ridge)

        # --- fit ---
        grp_fit = QtWidgets.QGroupBox("Final Proton Fit")
        fv = QtWidgets.QVBoxLayout(grp_fit)
        fit_note = QtWidgets.QLabel(
            "\u201cOptimize E-field\u201d fits E-field and rotation from the image (B is "
            "fixed -- see Advanced \u2192 Geometry). \u201cFixed E && B\u201d instead holds "
            "both at exactly the values you set and only fits rotation (a detector/scan "
            "alignment fact) -- the curve shown is then the pure theoretical parabola. "
            "The zero point is always locked to what Detect Zero found. A fit that does "
            "not converge is reported as FAILED, not silently replaced with a guessed "
            "E-field.")
        fit_note.setWordWrap(True)
        fit_note.setStyleSheet("color:#6f7c91; font-size: 11px;")
        fv.addWidget(fit_note)
        self.fit_mode_combo = QtWidgets.QComboBox()
        self.fit_mode_combo.addItems(["Optimize E-field (fit)", "Fixed E && B (theoretical)"])
        fv.addWidget(_row("Fit mode", self.fit_mode_combo))

        self.fixed_e_spin = _dspin(1.0, 1e9, 0, 1000.0, 1.0e5, "V/m")
        self.fixed_e_spin.setEnabled(False)
        fv.addWidget(_row("Fixed E field", self.fixed_e_spin))
        self.fit_mode_combo.currentIndexChanged.connect(
            lambda i: self.fixed_e_spin.setEnabled(i == 1))
        self.fit_btn = QtWidgets.QPushButton("Fit Proton Parabola")
        self.fit_btn.setObjectName("primaryAction")
        fv.addWidget(self.fit_btn)
        v.addWidget(grp_fit)

        # --- species / spectrum ---
        grp_analysis = QtWidgets.QGroupBox("Species && Spectrum")
        av = QtWidgets.QVBoxLayout(grp_analysis)
        self.species_btn = QtWidgets.QPushButton("Detect / Rank Species")
        self.spectrum_btn = QtWidgets.QPushButton("Extract Energy Spectrum")
        av.addWidget(self.species_btn)
        av.addWidget(self.spectrum_btn)
        v.addWidget(grp_analysis)

        v.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(basic)
        self.tabs.addTab(scroll, "Basic")

        self.detect_zero_btn.clicked.connect(self.requestDetectZero)
        self.search_proton_btn.clicked.connect(self.requestSearchProton)
        self.fit_btn.clicked.connect(self.requestFit)
        self.species_btn.clicked.connect(self.requestSpecies)
        self.spectrum_btn.clicked.connect(self.requestSpectrum)

    # =====================================================================
    # ADVANCED TAB
    # =====================================================================
    def _build_advanced_tab(self):
        adv = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(adv)
        v.setAlignment(QtCore.Qt.AlignTop)

        v.addWidget(self._build_geometry_box())
        v.addWidget(self._build_zero_advanced_box())
        v.addWidget(self._build_model_search_box())
        v.addWidget(self._build_detection_thresholds_box())
        v.addWidget(self._build_fit_advanced_box())
        v.addWidget(self._build_spectrum_advanced_box())
        v.addWidget(self._build_species_advanced_box())
        v.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(adv)
        self.tabs.addTab(scroll, "Advanced")

    def _build_geometry_box(self):
        box = CollapsibleBox("Geometry (Magnetic / Electric / Detector)", start_expanded=True)
        lay = QtWidgets.QVBoxLayout()

        lay.addWidget(QtWidgets.QLabel("Magnetic", objectName="sectionLabel"))
        self.g_bfield = _dspin(0.0, 10.0, 4, 0.01, 0.58, "T")
        self.g_magnet_len = _dspin(0.0, 5.0, 4, 0.001, 0.100, "m")
        self.g_post_magnet = _dspin(0.0, 5.0, 4, 0.001, 0.220, "m")
        lay.addWidget(_row("B field", self.g_bfield))
        lay.addWidget(_row("Magnet length", self.g_magnet_len))
        lay.addWidget(_row("Post-magnet distance", self.g_post_magnet))

        lay.addWidget(QtWidgets.QLabel("Electric", objectName="sectionLabel"))
        self.g_plate_len = _dspin(0.0, 5.0, 4, 0.001, 0.200, "m")
        self.g_post_plate = _dspin(0.0, 5.0, 4, 0.001, 0.010, "m")
        lay.addWidget(_row("Plate length", self.g_plate_len))
        lay.addWidget(_row("Post-plate distance", self.g_post_plate))

        lay.addWidget(QtWidgets.QLabel("Detector", objectName="sectionLabel"))
        self.g_pixel_size_um = _dspin(0.1, 5000.0, 3, 1.0, 50.0, "\u00b5m/px")
        lay.addWidget(_row("Pixel size", self.g_pixel_size_um))

        self.geom_a_label = QtWidgets.QLabel("--")
        self.geom_b_label = QtWidgets.QLabel("--")
        self.geom_a_label.setObjectName("valueLabel")
        self.geom_b_label.setObjectName("valueLabel")
        lay.addWidget(_row("Derived GEOM_A", self.geom_a_label))
        lay.addWidget(_row("Derived GEOM_B", self.geom_b_label))

        for w in (self.g_plate_len, self.g_post_plate, self.g_magnet_len, self.g_post_magnet):
            w.valueChanged.connect(self._update_derived_geometry)

        box.setContentLayout(lay)
        self._update_derived_geometry()
        return box

    def _update_derived_geometry(self):
        geom = GeometryParameters(
            plate_length=self.g_plate_len.value(), post_plate_distance=self.g_post_plate.value(),
            magnet_length=self.g_magnet_len.value(), post_magnet_distance=self.g_post_magnet.value())
        self.geom_a_label.setText(f"{geom.geom_a:.6e} m\u00b2")
        self.geom_b_label.setText(f"{geom.geom_b:.6e} m\u00b2")

    def _build_zero_advanced_box(self):
        box = CollapsibleBox("Zero-Point Detection")
        lay = QtWidgets.QVBoxLayout()
        self.zp_gaussian_sigma = _dspin(0.1, 20.0, 2, 0.1, 2.0, "px")
        self.zp_half_window = _ispin(1, 200, 10, "px")
        lay.addWidget(_row("Gaussian blur sigma", self.zp_gaussian_sigma))
        lay.addWidget(_row("Centroid half-window", self.zp_half_window))
        note = QtWidgets.QLabel(
            "The reference script's threshold-percentile / min-blob-area settings "
            "are kept below for compatibility but are not read by the algorithm "
            "actually executed (peak-search + centroid). See README.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#6f7c91; font-size: 11px;")
        lay.addWidget(note)
        self.zp_min_blob_area = _ispin(1, 10000, 6, "px\u00b2")
        lay.addWidget(_row("Min blob area (unused)", self.zp_min_blob_area))
        box.setContentLayout(lay)
        return box

    def _build_model_search_box(self):
        box = CollapsibleBox("Model Search (V3 Physics-Guided Proton Search)", start_expanded=True)
        lay = QtWidgets.QVBoxLayout()

        lay.addWidget(QtWidgets.QLabel("E-field search grid", objectName="sectionLabel"))
        self.ps_e_min = _dspin(1.0, 1e9, 0, 1000.0, 1.0e4, "V/m")
        self.ps_e_max = _dspin(1.0, 1e9, 0, 1000.0, 1.0e7, "V/m")
        self.ps_e_steps = _ispin(3, 200, 25, "steps")
        lay.addWidget(_row("E-field search min", self.ps_e_min))
        lay.addWidget(_row("E-field search max", self.ps_e_max))
        lay.addWidget(_row("E-field grid steps", self.ps_e_steps))

        lay.addWidget(QtWidgets.QLabel("Rotation search grid", objectName="sectionLabel"))
        self.ps_rot_max = _dspin(0.0, 45.0, 2, 0.5, 6.0, "deg")
        self.ps_rot_steps = _ispin(3, 101, 9, "steps")
        self.ps_local_refine_steps = _ispin(3, 101, 9, "steps")
        lay.addWidget(_row("Rotation search range (\u00b1)", self.ps_rot_max))
        lay.addWidget(_row("Rotation grid steps", self.ps_rot_steps))
        lay.addWidget(_row("Local refinement grid steps", self.ps_local_refine_steps))

        lay.addWidget(QtWidgets.QLabel("Sub-pixel refinement (along winning curve only)",
                                        objectName="sectionLabel"))
        self.ps_refine_enabled = QtWidgets.QCheckBox("Enable local centroid refinement")
        self.ps_refine_enabled.setChecked(True)
        lay.addWidget(self.ps_refine_enabled)
        self.ps_refine_half_window = _ispin(1, 200, 8, "px")
        lay.addWidget(_row("Refinement half-window", self.ps_refine_half_window))

        lay.addWidget(QtWidgets.QLabel("Fit requirements", objectName="sectionLabel"))
        self.rd_min_points = _ispin(1, 5000, 15, "pts")
        lay.addWidget(_row("Min points required for fit", self.rd_min_points))

        box.setContentLayout(lay)
        return box

    def _build_detection_thresholds_box(self):
        box = CollapsibleBox("Detection Thresholds", start_expanded=True)
        lay = QtWidgets.QVBoxLayout()
        note = QtWidgets.QLabel(
            "These thresholds decide whether a theoretical H\u207a curve counts as "
            "a real detection: what fraction of it must be significant "
            "(coverage), how unbroken that significant run must be "
            "(continuity), and how many background-sigmas above noise counts "
            "as significant (SNR threshold). The same thresholds are reused "
            "for species ranking.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#6f7c91; font-size: 11px;")
        lay.addWidget(note)

        self.ps_analysis_width = _ispin(1, 500, 11, "px")
        self.ps_bg_offset = _ispin(1, 2000, 40, "px")
        self.ps_snr_threshold = _dspin(0.0, 50.0, 2, 0.5, 3.0, "\u03c3")
        self.ps_min_coverage = _dspin(0.0, 1.0, 2, 0.05, 0.25, "")
        self.ps_min_continuity = _dspin(0.0, 1.0, 2, 0.05, 0.15, "")

        lay.addWidget(_row("Analysis width", self.ps_analysis_width))
        lay.addWidget(_row("Background offset", self.ps_bg_offset))
        lay.addWidget(_row("SNR significance threshold", self.ps_snr_threshold))
        lay.addWidget(_row("Min coverage (search)", self.ps_min_coverage))
        lay.addWidget(_row("Min continuity (search)", self.ps_min_continuity))
        box.setContentLayout(lay)
        return box

    def _build_fit_advanced_box(self):
        box = CollapsibleBox("Joint Fit")
        lay = QtWidgets.QVBoxLayout()
        self.fit_e_guess = _dspin(1.0, 1e9, 0, 1000.0, 1.0e5, "V/m")
        self.fit_e_lo = _dspin(1.0, 1e9, 0, 1000.0, 1e3, "V/m")
        self.fit_e_hi = _dspin(1.0, 1e9, 0, 1000.0, 1e8, "V/m")
        self.fit_rot_max = _dspin(0.0, 45.0, 2, 0.5, 6.0, "deg")
        self.fit_zero_search = _dspin(0.0, 500.0, 1, 1.0, 60.0, "px")
        self.fit_prior_sigma = _dspin(0.01, 500.0, 2, 0.5, 8.0, "px")
        self.fit_loss_combo = QtWidgets.QComboBox()
        self.fit_loss_combo.addItems(["soft_l1", "linear", "huber", "cauchy", "arctan"])
        self.fit_f_scale = _dspin(0.01, 100.0, 2, 0.1, 2.0, "")
        self.fit_max_nfev = _ispin(100, 200000, 20000, "eval")

        lay.addWidget(_row("E-field initial guess (fallback)", self.fit_e_guess))
        lay.addWidget(_row("E-field lower bound", self.fit_e_lo))
        lay.addWidget(_row("E-field upper bound", self.fit_e_hi))
        lay.addWidget(_row("Rotation bound (\u00b1)", self.fit_rot_max))
        lay.addWidget(_row("Robust loss", self.fit_loss_combo))
        lay.addWidget(_row("Loss f_scale", self.fit_f_scale))
        lay.addWidget(_row("Max function evaluations", self.fit_max_nfev))

        lay.addWidget(QtWidgets.QLabel(
            "The final fit always includes a small zero-point correction, "
            "bounded by the range below (V3 standard behavior).",
            objectName="sectionLabel"))
        lay.addWidget(_row("Zero search range (\u00b1)", self.fit_zero_search))
        lay.addWidget(_row("Zero prior sigma (legacy fit only)", self.fit_prior_sigma))

        box.setContentLayout(lay)
        return box

    def _build_spectrum_advanced_box(self):
        box = CollapsibleBox("Energy Spectrum")
        lay = QtWidgets.QVBoxLayout()
        self.sp_trace_width = _ispin(1, 500, 11, "px")
        self.sp_bg_offset = _ispin(1, 2000, 40, "px")
        self.sp_energy_max = _dspin(1.0, 1000.0, 1, 1.0, 80.0, "MeV")
        lay.addWidget(_row("Trace width", self.sp_trace_width))
        lay.addWidget(_row("Background offset", self.sp_bg_offset))
        lay.addWidget(_row("Max energy displayed", self.sp_energy_max))
        box.setContentLayout(lay)
        return box

    def _build_species_advanced_box(self):
        box = CollapsibleBox("Species List && Scoring")
        lay = QtWidgets.QVBoxLayout()
        self.sc_min_coverage = _dspin(0.0, 1.0, 2, 0.05, 0.15, "")
        self.sc_snr_threshold = _dspin(0.0, 50.0, 2, 0.5, 3.0, "\u03c3")
        lay.addWidget(_row("Min coverage fraction", self.sc_min_coverage))
        lay.addWidget(_row("SNR significance threshold", self.sc_snr_threshold))

        self.species_table = QtWidgets.QTableWidget(0, 4)
        self.species_table.setHorizontalHeaderLabels(["On", "Label", "Z", "A"])
        self.species_table.horizontalHeader().setStretchLastSection(True)
        self.species_table.verticalHeader().setVisible(False)
        self.species_table.setMinimumHeight(220)
        lay.addWidget(self.species_table)

        btn_row = QtWidgets.QHBoxLayout()
        self.species_select_all_btn = QtWidgets.QPushButton("Select All")
        self.species_deselect_all_btn = QtWidgets.QPushButton("Deselect All")
        self.species_add_btn = QtWidgets.QPushButton("Add")
        self.species_remove_btn = QtWidgets.QPushButton("Remove")
        self.species_reset_btn = QtWidgets.QPushButton("Reset Default List")
        for b in (self.species_select_all_btn, self.species_deselect_all_btn,
                  self.species_add_btn, self.species_remove_btn, self.species_reset_btn):
            btn_row.addWidget(b)
        lay.addLayout(btn_row)

        self.species_select_all_btn.clicked.connect(lambda: self._set_all_species_checked(True))
        self.species_deselect_all_btn.clicked.connect(lambda: self._set_all_species_checked(False))
        self.species_add_btn.clicked.connect(self._add_species_row)
        self.species_remove_btn.clicked.connect(self._remove_selected_species_row)
        self.species_reset_btn.clicked.connect(lambda: self._populate_species_table(
            [IonSpecies(sp.label, sp.Z, sp.A) for sp in DEFAULT_ION_SPECIES]))

        box.setContentLayout(lay)
        return box

    # -- species table helpers -------------------------------------------
    def _populate_species_table(self, species_list: List[IonSpecies]):
        self.species_table.setRowCount(0)
        for sp in species_list:
            self._append_species_row(sp.label, sp.Z, sp.A, enabled=True)

    def _append_species_row(self, label, Z, A, enabled=True):
        row = self.species_table.rowCount()
        self.species_table.insertRow(row)
        chk = QtWidgets.QTableWidgetItem()
        chk.setFlags(chk.flags() | QtCore.Qt.ItemIsUserCheckable)
        chk.setCheckState(QtCore.Qt.Checked if enabled else QtCore.Qt.Unchecked)
        self.species_table.setItem(row, 0, chk)
        self.species_table.setItem(row, 1, QtWidgets.QTableWidgetItem(str(label)))
        self.species_table.setItem(row, 2, QtWidgets.QTableWidgetItem(str(Z)))
        self.species_table.setItem(row, 3, QtWidgets.QTableWidgetItem(str(A)))

    def _set_all_species_checked(self, checked: bool):
        state = QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked
        for row in range(self.species_table.rowCount()):
            self.species_table.item(row, 0).setCheckState(state)

    def _add_species_row(self):
        self._append_species_row("New\u207a", 1, 1, enabled=True)

    def _remove_selected_species_row(self):
        rows = sorted({idx.row() for idx in self.species_table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.species_table.removeRow(r)

    # =====================================================================
    # get / set parameters
    # =====================================================================
    def set_parameters(self, params: AnalysisParameters):
        params = deepcopy(params)

        self.polarity_combo.setCurrentText(params.polarity_mode)
        self.flip_v_check.setChecked(params.flip_vertical)
        self.flip_h_check.setChecked(params.flip_horizontal)

        zp = params.zero_point
        self.zero_manual_check.setChecked(zp.use_manual_roi)
        self.zero_xmin.setValue(zp.x_min)
        self.zero_xmax.setValue(zp.x_max)
        self.zero_ymin.setValue(zp.y_min)
        self.zero_ymax.setValue(zp.y_max)
        self.zp_gaussian_sigma.setValue(zp.gaussian_sigma)
        self.zp_half_window.setValue(zp.half_window)
        self.zp_min_blob_area.setValue(zp.min_blob_area_px)

        ridge = params.ridge
        self.trace_direction_combo.setCurrentText(ridge.trace_direction)
        self.rd_min_points.setValue(ridge.min_points_for_fit)

        ps = params.proton_search
        self.ps_e_min.setValue(ps.e_search_min)
        self.ps_e_max.setValue(ps.e_search_max)
        self.ps_e_steps.setValue(ps.e_search_steps)
        self.ps_rot_max.setValue(ps.rotation_search_max_deg)
        self.ps_rot_steps.setValue(ps.rotation_search_steps)
        self.ps_local_refine_steps.setValue(ps.local_refine_steps)
        self.ps_refine_enabled.setChecked(ps.refine_enabled)
        self.ps_refine_half_window.setValue(ps.refine_half_window_px)
        self.ps_analysis_width.setValue(ps.analysis_width_px)
        self.ps_bg_offset.setValue(ps.bg_offset_px)
        self.ps_snr_threshold.setValue(ps.snr_threshold)
        self.ps_min_coverage.setValue(ps.min_coverage)
        self.ps_min_continuity.setValue(ps.min_continuity)

        fit = params.fit
        self.fit_e_guess.setValue(fit.e_field_initial_guess)
        self.fit_e_lo.setValue(fit.e_field_bounds[0])
        self.fit_e_hi.setValue(fit.e_field_bounds[1])
        self.fit_rot_max.setValue(fit.rotation_max_deg)
        self.fit_zero_search.setValue(fit.zero_search_px)
        self.fit_prior_sigma.setValue(fit.zero_refine_prior_sigma_px)
        self.fit_loss_combo.setCurrentText(fit.loss)
        self.fit_f_scale.setValue(fit.f_scale)
        self.fit_max_nfev.setValue(fit.max_nfev)
        self.fit_mode_combo.setCurrentIndex(1 if fit.mode == "fixed_e" else 0)
        self.fixed_e_spin.setValue(fit.fixed_e_field_value)
        self.fixed_e_spin.setEnabled(fit.mode == "fixed_e")

        spec = params.spectrum
        self.sp_trace_width.setValue(spec.trace_width_px)
        self.sp_bg_offset.setValue(spec.bg_offset_px)
        self.sp_energy_max.setValue(spec.energy_max_mev)

        sc = params.species
        self.sc_min_coverage.setValue(sc.min_coverage)
        self.sc_snr_threshold.setValue(sc.snr_threshold)
        self._populate_species_table(sc.species_list)
        self._species_styles = dict(sc.styles)   # V3: per-species curve display settings

        geom = params.geometry
        self.g_bfield.setValue(geom.b_field)
        self.g_magnet_len.setValue(geom.magnet_length)
        self.g_post_magnet.setValue(geom.post_magnet_distance)
        self.g_plate_len.setValue(geom.plate_length)
        self.g_post_plate.setValue(geom.post_plate_distance)
        self.g_pixel_size_um.setValue(geom.pixel_size * 1e6)
        self._update_derived_geometry()

    def get_parameters(self) -> AnalysisParameters:
        geometry = GeometryParameters(
            b_field=self.g_bfield.value(),
            plate_length=self.g_plate_len.value(),
            post_plate_distance=self.g_post_plate.value(),
            magnet_length=self.g_magnet_len.value(),
            post_magnet_distance=self.g_post_magnet.value(),
            pixel_size=self.g_pixel_size_um.value() * 1e-6,
        )

        zero_point = ZeroPointSettings(
            use_manual_roi=self.zero_manual_check.isChecked(),
            x_min=self.zero_xmin.value(), x_max=self.zero_xmax.value(),
            y_min=self.zero_ymin.value(), y_max=self.zero_ymax.value(),
            gaussian_sigma=self.zp_gaussian_sigma.value(),
            half_window=self.zp_half_window.value(),
            min_blob_area_px=self.zp_min_blob_area.value(),
        )

        ridge = RidgeSettings(
            trace_direction=self.trace_direction_combo.currentText(),
            min_points_for_fit=self.rd_min_points.value(),
        )

        proton_search = ProtonSearchSettings(
            e_search_min=self.ps_e_min.value(), e_search_max=self.ps_e_max.value(),
            e_search_steps=self.ps_e_steps.value(),
            rotation_search_max_deg=self.ps_rot_max.value(),
            rotation_search_steps=self.ps_rot_steps.value(),
            local_refine_steps=self.ps_local_refine_steps.value(),
            analysis_width_px=self.ps_analysis_width.value(),
            bg_offset_px=self.ps_bg_offset.value(),
            snr_threshold=self.ps_snr_threshold.value(),
            min_coverage=self.ps_min_coverage.value(),
            min_continuity=self.ps_min_continuity.value(),
            refine_enabled=self.ps_refine_enabled.isChecked(),
            refine_half_window_px=self.ps_refine_half_window.value(),
            mode="fixed_e" if self.fit_mode_combo.currentIndex() == 1 else "optimize_e",
            fixed_e_field_value=self.fixed_e_spin.value(),
        )

        fit = FitSettings(
            e_field_initial_guess=self.fit_e_guess.value(),
            e_field_bounds=(self.fit_e_lo.value(), self.fit_e_hi.value()),
            rotation_max_deg=self.fit_rot_max.value(),
            zero_search_px=self.fit_zero_search.value(),
            zero_refine_prior_sigma_px=self.fit_prior_sigma.value(),
            loss=self.fit_loss_combo.currentText(),
            f_scale=self.fit_f_scale.value(),
            max_nfev=self.fit_max_nfev.value(),
            mode="fixed_e" if self.fit_mode_combo.currentIndex() == 1 else "optimize_e",
            fixed_e_field_value=self.fixed_e_spin.value(),
        )

        spectrum = SpectrumSettings(
            trace_width_px=self.sp_trace_width.value(),
            bg_offset_px=self.sp_bg_offset.value(),
            energy_max_mev=self.sp_energy_max.value(),
        )

        species_list = []
        for row in range(self.species_table.rowCount()):
            chk = self.species_table.item(row, 0)
            if chk is None or chk.checkState() != QtCore.Qt.Checked:
                continue
            label = self.species_table.item(row, 1).text()
            try:
                Z = int(self.species_table.item(row, 2).text())
                A = int(self.species_table.item(row, 3).text())
            except (ValueError, AttributeError):
                continue
            species_list.append(IonSpecies(label, Z, A))
        species = SpeciesSettings(
            min_coverage=self.sc_min_coverage.value(),
            snr_threshold=self.sc_snr_threshold.value(),
            species_list=species_list or [IonSpecies("H\u207a", 1, 1)],
            styles=dict(self._species_styles),
        )

        return AnalysisParameters(
            geometry=geometry, zero_point=zero_point, ridge=ridge, proton_search=proton_search,
            fit=fit, spectrum=spectrum, species=species,
            polarity_mode=self.polarity_combo.currentText(),
            flip_vertical=self.flip_v_check.isChecked(),
            flip_horizontal=self.flip_h_check.isChecked(),
        )

    def update_zero_roi_fields(self, x1, y1, x2, y2):
        """Called by the main window when the ROI is drawn/edited on the image."""
        self.zero_xmin.blockSignals(True); self.zero_xmax.blockSignals(True)
        self.zero_ymin.blockSignals(True); self.zero_ymax.blockSignals(True)
        self.zero_xmin.setValue(int(round(min(x1, x2))))
        self.zero_xmax.setValue(int(round(max(x1, x2))))
        self.zero_ymin.setValue(int(round(min(y1, y2))))
        self.zero_ymax.setValue(int(round(max(y1, y2))))
        self.zero_xmin.blockSignals(False); self.zero_xmax.blockSignals(False)
        self.zero_ymin.blockSignals(False); self.zero_ymax.blockSignals(False)

    # =====================================================================
    # V3: per-species curve style persistence
    # =====================================================================
    def get_species_style(self, label: str) -> SpeciesStyle:
        return self._species_styles.get(label, SpeciesStyle())

    def set_species_style(self, label: str, style: SpeciesStyle):
        """Called by the main window after the user edits a species' curve
        appearance (color/width/line-style/X-range/label) via
        SpeciesStyleDialog. Stored here (not just on a transient
        AnalysisParameters instance) so it survives the next
        get_parameters() pull, which every analysis stage triggers."""
        self._species_styles[label] = style

    def remove_species_style(self, label: str):
        """'Reset to Default' from SpeciesStyleDialog -- drop any custom
        override so the species falls back to the automatic default
        (auto-assigned color, context-appropriate default width/line-style)
        the next time it is drawn."""
        self._species_styles.pop(label, None)
