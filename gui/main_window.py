"""
gui.main_window
=================
The application's main window. Owns a single `core.pipeline.AnalysisSession`
and drives it one stage at a time from GUI actions -- this file is the
only place science stage calls happen; every panel/dialog only displays
data it is given or emits a request signal.

V3 workflow: Load -> Detect Zero -> Search Proton (physics-guided,
replaces V2's component/ridge-based "Detect Ridge") -> Fit -> Species ->
Spectrum. A failed physics search or a failed final fit is reported as a
clear failure (never a fabricated fallback result) -- see
`core.pipeline.AnalysisSession`.

Manual ROI selection: `ImageViewer` emits `zeroRoiChanged` continuously
while a rectangle is being dragged and `zeroRoiFinished` on release/resize,
each carrying `(x1, y1, x2, y2)` in image-pixel coordinates; this window
feeds both straight into the Basic tab's Xmin/Xmax/Ymin/Ymax fields and
echoes them in the status bar/log.

Per-species curve style (color / thickness / solid-dashed-dotted /
displayed X-range / label text & position) is edited live and non-modally
via `gui.dialogs.species_style_dialog.SpeciesStyleDialog`, opened from the
Species tab's per-row "Style..." button. Every change is applied
immediately to the on-screen overlay through the exact same style
resolution (`core.curve_style`) that `app_io.export` uses for the exported
figures, so what you see in the app while narrowing down a curve's range
or repositioning its label is exactly what gets exported.
"""
from __future__ import annotations

import traceback
from pathlib import Path
from typing import List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from app_io.export import species_color_map
from core import image_processing as ip
from core.curve_style import clip_curve, label_text_for, resolve_label_anchor, resolve_species_style
from core.models import SpeciesStyle
from core.physics import theoretical_curve_px
from core.pipeline import AnalysisError, AnalysisSession
from gui import theme
from gui.dialogs.batch_dialog import BatchDialog
from gui.dialogs.export_dialog import ExportDialog
from gui.dialogs.fit_diagnostics_dialog import FitDiagnosticsDialog
from gui.dialogs.species_style_dialog import SpeciesStyleDialog
from gui.dialogs.validation_dialog import ValidationDialog
from gui.image_viewer import ImageViewer, MODE_ANGLE, MODE_CROP_ROI, MODE_LINE, MODE_PAN, \
    MODE_POINT, MODE_ZERO_ROI
from gui.panels.log_panel import LogPanel
from gui.panels.measurements_panel import MeasurementsPanel
from gui.panels.parameters_panel import ParametersPanel
from gui.panels.results_panel import ResultsPanel
from gui.panels.spectrum_panel import SpectrumPanel
from gui.panels.species_panel import SpeciesPanel

TIFF_FILTER = "TIFF images (*.tif *.tiff *.TIF *.TIFF)"
PROJECT_FILTER = "Thomson Parabola Analyzer project (*.tpaproj)"


def _h_plus_label(species_settings) -> Optional[str]:
    """The configured label for Z=1, A=1 (normally 'H+'), or None if the
    species list has no proton entry. The SAME species-style editor that
    controls every other species' appearance also controls the final
    proton fit curve's appearance, keyed by this label."""
    for sp in species_settings.species_list:
        if sp.Z == 1 and sp.A == 1:
            return sp.label
    return None


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Thomson Parabola Analyzer")
        self.resize(1600, 980)

        self.session = AnalysisSession()
        self._file_queue = []
        self._file_queue_index = -1
        self._current_theme = theme.DEFAULT_THEME
        self._species_colors = {}

        # V3: refinement points are diagnostic only -- never part of the
        # final proton figure -- so they default to hidden.
        self._overlay_visible = {"zero": True, "ridge": False, "fit": True, "species": True}

        # Non-modal per-species style editors, keyed by species label, so
        # re-clicking "Style..." on an already-open species raises the
        # existing dialog instead of opening a duplicate.
        self._style_dialogs: dict = {}

        # Curve-range "pick two points on the image" workflow state.
        self._range_picking_for: Optional[str] = None
        self._range_picking_clicks: List[float] = []
        self._mode_before_picking = MODE_PAN

        self._build_central()
        self._build_docks()
        self._build_toolbar()
        self._build_menus()
        self._wire_signals()

        self.statusBar().showMessage("Ready. Open a TIFF to begin.")
        self._apply_theme(theme.DEFAULT_THEME)

    # =====================================================================
    # Construction
    # =====================================================================
    def _build_central(self):
        self.image_viewer = ImageViewer()
        self.setCentralWidget(self.image_viewer)

    def _build_docks(self):
        self.params_panel = ParametersPanel()
        dock_params = QtWidgets.QDockWidget("Parameters", self)
        dock_params.setWidget(self.params_panel)
        dock_params.setObjectName("dock_params")
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock_params)

        self.results_panel = ResultsPanel()
        self.species_panel = SpeciesPanel()
        self.spectrum_panel = SpectrumPanel()

        right_tabs = QtWidgets.QTabWidget()
        right_tabs.addTab(self.results_panel, "Results")
        right_tabs.addTab(self.species_panel, "Species")
        right_tabs.addTab(self.spectrum_panel, "Spectrum")
        dock_right = QtWidgets.QDockWidget("Analysis", self)
        dock_right.setWidget(right_tabs)
        dock_right.setObjectName("dock_analysis")
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock_right)

        self.log_panel = LogPanel()
        self.measurements_panel = MeasurementsPanel()
        bottom_tabs = QtWidgets.QTabWidget()
        bottom_tabs.addTab(self.log_panel, "Log")
        bottom_tabs.addTab(self.measurements_panel, "Measurements")
        dock_bottom = QtWidgets.QDockWidget("Log && Measurements", self)
        dock_bottom.setWidget(bottom_tabs)
        dock_bottom.setObjectName("dock_bottom")
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dock_bottom)

        self._dock_params = dock_params
        self._dock_right = dock_right
        self._dock_bottom = dock_bottom

    def _build_toolbar(self):
        tb = QtWidgets.QToolBar("Main")
        tb.setObjectName("main_toolbar")
        tb.setIconSize(QtCore.QSize(18, 18))
        self.addToolBar(tb)

        act_open = QtGui.QAction("Open TIFF", self)
        act_open.triggered.connect(self.open_image_dialog)
        tb.addAction(act_open)

        act_prev = QtGui.QAction("\u2190 Prev", self)
        act_prev.triggered.connect(self.load_previous_in_queue)
        act_next = QtGui.QAction("Next \u2192", self)
        act_next.triggered.connect(self.load_next_in_queue)
        tb.addAction(act_prev)
        tb.addAction(act_next)
        tb.addSeparator()

        self._mode_group = QtGui.QActionGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_actions = {}

        def add_mode_action(text, mode):
            act = QtGui.QAction(text, self, checkable=True)
            act.triggered.connect(lambda: self._set_viewer_mode(mode))
            self._mode_group.addAction(act)
            tb.addAction(act)
            self._mode_actions[mode] = act
            return act

        self.act_pan = add_mode_action("Pan", MODE_PAN)
        self.act_zero_roi = add_mode_action("Zero ROI", MODE_ZERO_ROI)
        self.act_crop_roi = add_mode_action("Crop ROI", MODE_CROP_ROI)
        self.act_point = add_mode_action("Point", MODE_POINT)
        self.act_line = add_mode_action("Line", MODE_LINE)
        self.act_angle = add_mode_action("Angle", MODE_ANGLE)
        self.act_pan.setChecked(True)
        tb.addSeparator()

        act_reset_view = QtGui.QAction("Fit to Window", self)
        act_reset_view.triggered.connect(self.image_viewer.reset_view)
        tb.addAction(act_reset_view)
        tb.addSeparator()

        tb.addWidget(QtWidgets.QLabel(" Colormap: "))
        self.colormap_combo = QtWidgets.QComboBox()
        self.colormap_combo.addItems(["inferno", "viridis", "magma", "plasma", "grey", "cividis"])
        self.colormap_combo.currentTextChanged.connect(self.image_viewer.set_colormap)
        tb.addWidget(self.colormap_combo)

        self.grid_action = QtGui.QAction("Grid", self, checkable=True)
        self.grid_action.toggled.connect(self.image_viewer.show_grid)
        tb.addAction(self.grid_action)

        self.scalebar_action = QtGui.QAction("Scale Bar", self, checkable=True)
        self.scalebar_action.toggled.connect(self._on_scalebar_toggled)
        tb.addAction(self.scalebar_action)

        self.main_toolbar = tb

    def _set_viewer_mode(self, mode: str):
        self.image_viewer.set_mode(mode)
        act = self._mode_actions.get(mode)
        if act is not None:
            act.setChecked(True)

    def _build_menus(self):
        menubar = self.menuBar()

        # -- File --
        m_file = menubar.addMenu("&File")
        m_file.addAction(self._act("Open TIFF\u2026", self.open_image_dialog, "Ctrl+O"))
        m_file.addAction(self._act("Open Multiple TIFFs\u2026", self.open_multiple_dialog))
        m_file.addAction(self._act("Open Folder\u2026", self.open_folder_dialog))
        m_file.addSeparator()
        m_file.addAction(self._act("Save Project\u2026", self.save_project_dialog, "Ctrl+S"))
        m_file.addAction(self._act("Open Project\u2026", self.open_project_dialog, "Ctrl+Shift+O"))
        m_file.addSeparator()
        m_file.addAction(self._act("Export Results\u2026", self.export_dialog, "Ctrl+E"))
        m_file.addSeparator()
        m_file.addAction(self._act("Exit", self.close))

        # -- View --
        m_view = menubar.addMenu("&View")
        theme_menu = m_view.addMenu("Theme")
        theme_group = QtGui.QActionGroup(self)
        act_light = QtGui.QAction("Light", self, checkable=True, checked=True)
        act_dark = QtGui.QAction("Dark", self, checkable=True)
        for act, name in ((act_light, "light"), (act_dark, "dark")):
            theme_group.addAction(act)
            theme_menu.addAction(act)
            act.triggered.connect(lambda checked, n=name: self._apply_theme(n))
        m_view.addSeparator()
        m_view.addAction(self._dock_params.toggleViewAction())
        m_view.addAction(self._dock_right.toggleViewAction())
        m_view.addAction(self._dock_bottom.toggleViewAction())
        m_view.addSeparator()
        overlay_menu = m_view.addMenu("Overlays")
        self.act_show_zero = self._checkable_overlay_action(overlay_menu, "Zero Marker", "zero")
        self.act_show_ridge = self._checkable_overlay_action(
            overlay_menu, "Refinement Points (debug)", "ridge", checked=False)
        self.act_show_fit = self._checkable_overlay_action(overlay_menu, "Final Proton Fit", "fit")
        self.act_show_species = self._checkable_overlay_action(overlay_menu, "Species Curves",
                                                                  "species")

        # -- Analysis --
        m_analysis = menubar.addMenu("&Analysis")
        m_analysis.addAction(self._act("Detect Zero Point", self.on_detect_zero, "Ctrl+1"))
        m_analysis.addAction(self._act("Search Proton (Physics-Guided)", self.on_search_proton,
                                        "Ctrl+2"))
        m_analysis.addAction(self._act("Fit Proton Parabola", self.on_fit, "Ctrl+3"))
        m_analysis.addAction(self._act("Detect / Rank Species", self.on_species, "Ctrl+4"))
        m_analysis.addAction(self._act("Extract Energy Spectrum", self.on_spectrum, "Ctrl+5"))
        m_analysis.addSeparator()
        m_analysis.addAction(self._act("Reset Fit / Downstream Results", self.on_reset_fit))
        m_analysis.addAction(self._act("Fit Diagnostics\u2026", self.open_fit_diagnostics))

        # -- Tools --
        m_tools = menubar.addMenu("&Tools")
        m_tools.addAction(self._act("Batch Processing\u2026", self.open_batch_dialog))
        m_tools.addAction(self._act("Validate Against Reference Script\u2026",
                                     self.open_validation_dialog))

        # -- Help --
        m_help = menubar.addMenu("&Help")
        m_help.addAction(self._act("About", self.show_about))

    def _act(self, text, slot, shortcut=None):
        act = QtGui.QAction(text, self)
        act.triggered.connect(slot)
        if shortcut:
            act.setShortcut(shortcut)
        return act

    def _checkable_overlay_action(self, menu, text, key, checked=True):
        act = QtGui.QAction(text, self, checkable=True, checked=checked)
        act.toggled.connect(lambda checked_: self._on_overlay_toggle(key, checked_))
        menu.addAction(act)
        return act

    def _wire_signals(self):
        # ROI drawn/edited on the image -> numeric fields + status/log
        self.image_viewer.zeroRoiChanged.connect(self._on_zero_roi_live)
        self.image_viewer.zeroRoiFinished.connect(self._on_zero_roi_finished)
        self.image_viewer.cropRoiFinished.connect(self._on_crop_roi_finished)

        # measurement tools (also the channel for curve-range picking)
        self.image_viewer.pointPicked.connect(self._on_point_picked)
        self.image_viewer.lineMeasured.connect(self._on_line_measured)
        self.image_viewer.angleMeasured.connect(self._on_angle_measured)

        # parameter panel stage buttons
        self.params_panel.requestDetectZero.connect(self.on_detect_zero)
        self.params_panel.requestSearchProton.connect(self.on_search_proton)
        self.params_panel.requestFit.connect(self.on_fit)
        self.params_panel.requestSpecies.connect(self.on_species)
        self.params_panel.requestSpectrum.connect(self.on_spectrum)
        self.params_panel.reset_roi_btn.clicked.connect(self.image_viewer.clear_roi)

        # species / spectrum panel buttons
        self.species_panel.detectRequested.connect(self.on_species)
        self.species_panel.visibilityChanged.connect(self._refresh_species_overlay)
        self.species_panel.styleEditRequested.connect(self._open_species_style_dialog)
        self.spectrum_panel.extractRequested.connect(self.on_spectrum)
        self.spectrum_panel.exportCsvRequested.connect(self._export_spectrum_csv)
        self.spectrum_panel.exportFigureRequested.connect(self._export_spectrum_figure)

    # =====================================================================
    # Theme
    # =====================================================================
    def _apply_theme(self, name: str):
        self._current_theme = name
        theme.apply_theme(QtWidgets.QApplication.instance(), name)
        colors = theme.plot_colors(name)
        self.image_viewer.apply_plot_theme(colors["plot_bg"], colors["plot_fg"])

    # =====================================================================
    # File open / navigation
    # =====================================================================
    def open_image_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open TIFF", "", TIFF_FILTER)
        if path:
            self._file_queue = [Path(path)]
            self._file_queue_index = 0
            self.load_image_path(path)

    def open_multiple_dialog(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Open TIFFs", "", TIFF_FILTER)
        if paths:
            self._file_queue = [Path(p) for p in paths]
            self._file_queue_index = 0
            self.load_image_path(paths[0])

    def open_folder_dialog(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Open Folder of TIFFs")
        if not d:
            return
        found = set()
        for pattern in ("*.tif", "*.TIF", "*.tiff", "*.TIFF"):
            found.update(Path(d).glob(pattern))
        files = sorted(found, key=lambda p: p.name.lower())
        if not files:
            self._show_error(f"No TIFF files found in {d}")
            return
        self._file_queue = files
        self._file_queue_index = 0
        self.load_image_path(files[0])

    def load_next_in_queue(self):
        if not self._file_queue or self._file_queue_index >= len(self._file_queue) - 1:
            return
        self._file_queue_index += 1
        self.load_image_path(self._file_queue[self._file_queue_index])

    def load_previous_in_queue(self):
        if not self._file_queue or self._file_queue_index <= 0:
            return
        self._file_queue_index -= 1
        self.load_image_path(self._file_queue[self._file_queue_index])

    def load_image_path(self, path):
        self.session.params = self.params_panel.get_parameters()
        try:
            self.session.load_image(path)
        except AnalysisError as exc:
            self._show_error(str(exc))
            return

        self._close_all_style_dialogs()
        self.results_panel.clear()
        self.species_panel.clear()
        self.spectrum_panel.clear()
        self.image_viewer.set_zero_marker(None, None, visible=False)
        self.image_viewer.set_ridge_points(None, None, visible=False)
        self.image_viewer.set_fit_curve(None, None, visible=False)
        self.image_viewer.set_species_curves([], visible=False)
        self.image_viewer.clear_roi()

        self.image_viewer.set_image(self.session.signal)
        shape = self.session.signal.shape
        self.results_panel.update_image(Path(path).name, shape, self.session.polarity_mode)
        self.setWindowTitle(f"Thomson Parabola Analyzer \u2014 {Path(path).name}")
        self.log_panel.ok(f"Loaded {Path(path).name}  ({shape[1]}\u00d7{shape[0]} px, "
                           f"polarity={self.session.polarity_mode})")
        self.statusBar().showMessage(f"Loaded {Path(path).name}")

        # pre-place the zero ROI rectangle from the current parameters so
        # the user can see/adjust it immediately
        zp = self.session.params.zero_point
        if zp.use_manual_roi:
            self.image_viewer.set_zero_roi(zp.x_min, zp.y_min, zp.x_max, zp.y_max)

    # =====================================================================
    # ROI / measurement callbacks
    # =====================================================================
    def _on_zero_roi_live(self, x1, y1, x2, y2):
        self.params_panel.update_zero_roi_fields(x1, y1, x2, y2)
        self.statusBar().showMessage(
            f"Zero ROI: X[{x1:.0f}, {x2:.0f}]  Y[{y1:.0f}, {y2:.0f}]  "
            f"({abs(x2 - x1):.0f}\u00d7{abs(y2 - y1):.0f} px)")

    def _on_zero_roi_finished(self, x1, y1, x2, y2):
        self.params_panel.update_zero_roi_fields(x1, y1, x2, y2)
        self.log_panel.info(
            f"Zero-point ROI set: Xmin={x1:.0f} Xmax={x2:.0f} Ymin={y1:.0f} Ymax={y2:.0f} px")

    def _on_crop_roi_finished(self, x1, y1, x2, y2):
        if self.session.signal is None:
            return
        reply = QtWidgets.QMessageBox.question(
            self, "Crop image",
            f"Crop the loaded image to X[{x1:.0f}, {x2:.0f}]  Y[{y1:.0f}, {y2:.0f}]?\n\n"
            "This changes the pixel coordinate origin -- the zero point and all "
            "downstream results will be reset.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        if reply != QtWidgets.QMessageBox.Yes:
            self.image_viewer.clear_roi()
            return
        self._apply_crop(x1, y1, x2, y2)

    def _apply_crop(self, x1, y1, x2, y2):
        h, w = self.session.signal.shape
        x1i, y1i = max(0, int(round(x1))), max(0, int(round(y1)))
        x2i, y2i = min(w, int(round(x2))), min(h, int(round(y2)))
        if x2i <= x1i or y2i <= y1i:
            self._show_error("Invalid crop region.")
            return
        self.session.raw_gray = self.session.raw_gray[y1i:y2i, x1i:x2i]
        self.session.signal = self.session.signal[y1i:y2i, x1i:x2i]
        self.session.background_sigma = ip.estimate_background_sigma(self.session.signal)
        self.session.zero_point = None
        self.session._reset_downstream("zero")

        self._close_all_style_dialogs()
        self.image_viewer.clear_roi()
        self.image_viewer.set_zero_marker(None, None, visible=False)
        self.image_viewer.set_ridge_points(None, None, visible=False)
        self.image_viewer.set_fit_curve(None, None, visible=False)
        self.image_viewer.set_species_curves([], visible=False)
        self.image_viewer.set_image(self.session.signal)
        self.results_panel.clear()
        self.species_panel.clear()
        self.spectrum_panel.clear()
        self.results_panel.update_image(Path(self.session.filepath).name,
                                         self.session.signal.shape, self.session.polarity_mode)
        self.log_panel.warn(f"Cropped to X[{x1i},{x2i}] Y[{y1i},{y2i}] px -- "
                             f"zero point and all downstream results were reset.")

    def reset_crop(self):
        if self.session.filepath is not None:
            self.load_image_path(self.session.filepath)

    def _on_point_picked(self, x, y):
        # Curve-range picking takes priority over normal point measurement
        # while a SpeciesStyleDialog has requested it.
        if self._range_picking_for is not None:
            self._handle_range_pick_click(x)
            return
        px_size = self.params_panel.get_parameters().geometry.pixel_size
        self.measurements_panel.add_point(x, y, px_size)
        self.log_panel.info(f"Point picked: ({x:.2f}, {y:.2f}) px")

    def _on_line_measured(self, x1, y1, x2, y2):
        px_size = self.params_panel.get_parameters().geometry.pixel_size
        self.measurements_panel.add_line(x1, y1, x2, y2, px_size)

    def _on_angle_measured(self, Ax, Ay, Bx, By, Cx, Cy, angle_deg):
        self.measurements_panel.add_angle(Ax, Ay, Bx, By, Cx, Cy, angle_deg)

    def _on_scalebar_toggled(self, checked):
        px_size = self.params_panel.get_parameters().geometry.pixel_size
        self.image_viewer.set_scale_bar(px_size, checked)

    def _on_overlay_toggle(self, key, checked):
        self._overlay_visible[key] = checked
        self._refresh_overlays()

    # =====================================================================
    # Analysis stages (V3)
    # =====================================================================
    def on_detect_zero(self):
        if self.session.signal is None:
            self._show_error("Load an image first.")
            return
        self.session.params = self.params_panel.get_parameters()
        try:
            zp = self.session.detect_zero()
        except AnalysisError as exc:
            self._show_error(str(exc))
            return
        self.results_panel.update_zero_point(zp)
        self.image_viewer.set_fit_curve(None, None, visible=False)
        self.image_viewer.set_species_curves([], visible=False)
        self.image_viewer.set_ridge_points(None, None, visible=False)
        self.species_panel.clear()
        self.spectrum_panel.clear()
        self._refresh_overlays()
        self.log_panel.ok(f"Zero point detected at ({zp.x:.2f}, {zp.y:.2f}) px "
                           f"(confidence={zp.confidence:.3g})")
        self.statusBar().showMessage("Zero point detected.")

    def on_search_proton(self):
        """V3: physics-guided H+ candidate search -- replaces V2's
        component/brightness-based 'Detect Ridge'. The proton trajectory is
        selected by comparing theoretical H+ curves to the image, never by
        picking the brightest/longest image component."""
        if self.session.zero_point is None:
            self._show_error("Detect the zero point before searching for the proton.")
            return
        self.session.params = self.params_panel.get_parameters()
        try:
            search = self.session.search_proton(log=self.log_panel.info)
        except AnalysisError as exc:
            self._show_error(str(exc))
            return
        self.results_panel.update_search(search)
        self.image_viewer.set_fit_curve(None, None, visible=False)
        self.image_viewer.set_species_curves([], visible=False)
        self.species_panel.clear()
        self.spectrum_panel.clear()
        self._refresh_overlays()
        self.log_panel.ok(f"Proton candidate found: direction={search.direction}  "
                           f"score={search.score:.3g}  coverage={search.coverage:.2f}  "
                           f"continuity={search.continuity:.2f}  mean SNR={search.mean_snr:.2f}")
        self.statusBar().showMessage("Physics-guided proton search complete.")

    def on_fit(self):
        if self.session.proton_search is None or not self.session.proton_search.valid:
            self._show_error("Run the physics-guided proton search before fitting.")
            return
        self.session.params = self.params_panel.get_parameters()
        try:
            fit = self.session.run_fit()
        except AnalysisError as exc:
            # V3: a failed fit is a real failure, not a fallback -- surface
            # it clearly and leave species/spectrum unavailable.
            if self.session.fit:
                self.results_panel.update_fit(self.session.fit)
            self.image_viewer.set_fit_curve(None, None, visible=False)
            self._show_error(str(exc))
            self.statusBar().showMessage("Proton fit failed -- no scientifically valid result.")
            return
        except Exception as exc:  # noqa: BLE001
            self._show_unexpected_error("Fit failed", exc)
            return

        self.results_panel.update_fit(fit)
        self.image_viewer.set_species_curves([], visible=False)
        self.species_panel.clear()
        self.spectrum_panel.clear()
        self._refresh_overlays()
        self.log_panel.ok(f"Fit converged: E={fit.E_field:.4e} V/m, "
                           f"rot={fit.rotation_deg:+.3f}\u00b0, RMS\u27c2={fit.residual_rms_px:.3f} px, "
                           f"direction={fit.direction}")
        self.statusBar().showMessage("Fit complete.")

    def on_species(self):
        if self.session.fit is None or not self.session.fit.success:
            self._show_error("A valid proton fit is required before ranking species.")
            return
        self.session.params = self.params_panel.get_parameters()
        try:
            scores = self.session.run_species()
        except AnalysisError as exc:
            self._show_error(str(exc))
            return
        self._species_colors = species_color_map(self.session.params.species)
        self.species_panel.set_scores(scores)
        self._refresh_species_overlay()
        top = next((d for d in scores if d.score > 0), None)
        if top:
            self.log_panel.ok(f"Top species: {top.label} (SNR={top.mean_snr:.2f}, "
                               f"coverage={top.coverage:.2f}, continuity={top.continuity:.2f})")
        else:
            self.log_panel.warn("No species passed the significance threshold.")
        self.statusBar().showMessage("Species ranked.")

    def on_spectrum(self):
        if self.session.fit is None or not self.session.fit.success:
            self._show_error("A valid proton fit is required before extracting the spectrum.")
            return
        self.session.params = self.params_panel.get_parameters()
        try:
            spectrum = self.session.run_spectrum()
        except AnalysisError as exc:
            self._show_error(str(exc))
            return
        self.results_panel.update_energy(spectrum)
        self.spectrum_panel.set_spectrum(spectrum)
        if len(spectrum.energy_mev) == 0:
            self.log_panel.warn("Spectrum extraction produced no points -- check the fit "
                                 "and background offset settings.")
        else:
            self.log_panel.ok(f"Spectrum extracted: Emin={spectrum.e_min:.2f} MeV, "
                               f"Emax={spectrum.e_max:.2f} MeV, Epeak={spectrum.e_peak:.2f} MeV")
        self.statusBar().showMessage("Spectrum extracted.")

    def on_reset_fit(self):
        self.session.fit = None
        self.session.species_scores = []
        self.session.spectrum = None
        self.image_viewer.set_fit_curve(None, None, visible=False)
        self.image_viewer.set_species_curves([], visible=False)
        self.species_panel.clear()
        self.spectrum_panel.clear()
        self.log_panel.info("Fit and downstream results reset.")

    # =====================================================================
    # Overlays (V3: styled via core.curve_style, matching app_io.export)
    # =====================================================================
    def _refresh_overlays(self):
        s = self.session
        zp = s.zero_point
        self.image_viewer.set_zero_marker(
            zp.x if zp else None,
            zp.y if zp else None,
            visible=self._overlay_visible["zero"] and zp is not None
        )

        # Refinement points (debug only -- never part of the final figure;
        # hidden by default, see __init__).
        ridge = s.ridge
        self.image_viewer.set_ridge_points(
            ridge.x if ridge else None,
            ridge.y if ridge else None,
            visible=self._overlay_visible["ridge"]
            and ridge is not None
            and len(ridge) > 0
        )

        fit = s.fit
        if fit is not None and fit.success and s.signal is not None:
            x_curve, y_curve = theoretical_curve_px(
                s.signal.shape,
                (fit.x0, fit.y0),
                fit.E_field,
                fit.rotation_deg,
                1,
                1,
                s.params.geometry,
                fit.direction or "RIGHT"
            )

            h_label = _h_plus_label(s.params.species)
            style = (
                self.params_panel.get_species_style(h_label)
                if h_label else SpeciesStyle()
            )

            if not style.color:
                style = SpeciesStyle(**{
                    **style.__dict__,
                    "color": "#e9c341"
                })

            if h_label not in (s.params.species.styles or {}):
                # No explicit user override yet -- use the proton-appropriate
                # default (thicker, solid) rather than the thin dashed
                # default other species get.
                style = SpeciesStyle(**{
                    **style.__dict__,
                    "line_width": style.line_width or 2.8,
                    "line_style": "solid"
                })

            xc, yc = clip_curve(
                x_curve,
                y_curve,
                style.x_min,
                style.x_max
            )

            label_pos = (
                resolve_label_anchor(
                    xc,
                    yc,
                    style,
                    trace_direction=fit.direction or "RIGHT"
                )
                if style.label_visible else None
            )

            self.image_viewer.set_fit_curve(
                xc,
                yc,
                visible=self._overlay_visible["fit"],
                color=style.color,
                line_width=style.line_width,
                line_style=style.line_style,
                label_text=label_text_for(
                    h_label or "H\u207a",
                    style
                ),
                label_pos=label_pos,
                label_visible=style.label_visible
            )
        else:
            self.image_viewer.set_fit_curve(
                None,
                None,
                visible=False
            )

        self._refresh_species_overlay()


    def _refresh_species_overlay(self):
        s = self.session

        if (
            s.fit is None
            or not s.fit.success
            or not s.species_scores
            or s.signal is None
        ):
            self.image_viewer.set_species_curves(
                [],
                visible=False
            )
            return

        visible_labels = self.species_panel.visible_labels()

        top3 = {
            d.label
            for d in sorted(
                s.species_scores,
                key=lambda d: d.rank
            )[:3]
            if d.score > 0
        }

        auto_colors = species_color_map(s.params.species)
        curves = []

        for d in s.species_scores:
            if d.label not in visible_labels:
                continue

            x_curve, y_curve = theoretical_curve_px(
                s.signal.shape,
                (s.fit.x0, s.fit.y0),
                s.fit.E_field,
                s.fit.rotation_deg,
                d.Z,
                d.A,
                s.params.geometry,
                s.fit.direction or "RIGHT"
            )

            default_width, default_style = (
                (3.0, "solid")
                if d.label in top3
                else (1.2, "dashed")
            )

            style = resolve_species_style(
                d.label,
                s.params.species,
                auto_colors,
                default_width,
                default_style
            )

            xc, yc = clip_curve(
                x_curve,
                y_curve,
                style.x_min,
                style.x_max
            )

            if len(xc) < 2:
                continue

            label_pos = (
                resolve_label_anchor(
                    xc,
                    yc,
                    style,
                    trace_direction=s.fit.direction or "RIGHT"
                )
                if style.label_visible else None
            )

            curves.append(dict(
                x=xc,
                y=yc,
                color=style.color,
                line_width=style.line_width,
                line_style=style.line_style,
                label=label_text_for(d.label, style),
                label_pos=label_pos,
                label_visible=style.label_visible
            ))

        self.image_viewer.set_species_curves(
            curves,
            visible=self._overlay_visible["species"]
        )

    # =====================================================================
    # Per-species curve style editor (V3)
    # =====================================================================
    def _current_curve_x_bounds(self, label: str, Z: int, A: int):
        s = self.session
        if s.fit is None or not s.fit.success or s.signal is None:
            return None
        x_curve, _ = theoretical_curve_px(
            s.signal.shape, (s.fit.x0, s.fit.y0), s.fit.E_field, s.fit.rotation_deg, Z, A,
            s.params.geometry, s.fit.direction or "RIGHT")
        if len(x_curve) < 2:
            return None
        return float(x_curve.min()), float(x_curve.max())

    def _open_species_style_dialog(self, label: str):
        existing = self._style_dialogs.get(label)
        if existing is not None:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return

        score = next((d for d in self.session.species_scores if d.label == label), None)
        Z, A = (score.Z, score.A) if score else (1, 1)
        style = self.params_panel.get_species_style(label)
        bounds = self._current_curve_x_bounds(label, Z, A)

        dlg = SpeciesStyleDialog(label, style, curve_x_bounds=bounds, parent=self)
        dlg.styleChanged.connect(self._on_species_style_changed)
        dlg.pickRangeRequested.connect(self._on_pick_range_requested)
        dlg.resetRequested.connect(self._on_species_style_reset)
        dlg.finished.connect(lambda _r, lbl=label: self._style_dialogs.pop(lbl, None))
        self._style_dialogs[label] = dlg
        dlg.show()

    def _close_all_style_dialogs(self):
        for dlg in list(self._style_dialogs.values()):
            dlg.close()
        self._style_dialogs.clear()
        self._range_picking_for = None
        self._range_picking_clicks = []

    def _on_species_style_changed(self, label: str, style: SpeciesStyle):
        self.params_panel.set_species_style(label, style)
        self.session.params = self.params_panel.get_parameters()
        self._refresh_overlays()

    def _on_species_style_reset(self, label: str):
        self.params_panel.remove_species_style(label)
        self.session.params = self.params_panel.get_parameters()
        self._refresh_overlays()
        self.log_panel.info(f"Curve style for {label} reset to default.")

    def _on_pick_range_requested(self, label: str):
        self._range_picking_for = label
        self._range_picking_clicks = []
        self._mode_before_picking = self.image_viewer.viewbox.mode
        self._set_viewer_mode(MODE_POINT)
        self.statusBar().showMessage(
            f"Click 2 points on the image to set the displayed range for {label} "
            f"(0 of 2 picked)\u2026")

    def _handle_range_pick_click(self, x: float):
        self._range_picking_clicks.append(x)
        n = len(self._range_picking_clicks)
        label = self._range_picking_for
        if n < 2:
            self.statusBar().showMessage(
                f"Click 1 more point on the image to set the displayed range for {label} "
                f"({n} of 2 picked)\u2026")
            return

        x1, x2 = self._range_picking_clicks
        dlg = self._style_dialogs.get(label)
        if dlg is not None:
            dlg.set_range_from_pick(x1, x2)
        else:
            # Dialog was closed mid-pick -- apply directly so the click
            # wasn't wasted.
            style = self.params_panel.get_species_style(label)
            style = SpeciesStyle(**{**style.__dict__, "x_min": min(x1, x2), "x_max": max(x1, x2)})
            self._on_species_style_changed(label, style)

        self.log_panel.ok(f"{label} displayed range set to X[{min(x1, x2):.1f}, "
                           f"{max(x1, x2):.1f}] px")
        self._range_picking_for = None
        self._range_picking_clicks = []
        self._set_viewer_mode(self._mode_before_picking)
        self.statusBar().showMessage("Range set.")

    # =====================================================================
    # Project save / load
    # =====================================================================
    def save_project_dialog(self):
        if self.session.signal is None:
            self._show_error("Load an image before saving a project.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Project", "", PROJECT_FILTER)
        if not path:
            return
        from app_io.project_io import save_project
        try:
            save_project(path, self.session.filepath, self.params_panel.get_parameters(),
                         zero_point=self.session.zero_point, ridge=self.session.ridge,
                         fit=self.session.fit, species_scores=self.session.species_scores,
                         spectrum=self.session.spectrum)
        except Exception as exc:  # noqa: BLE001
            self._show_unexpected_error("Could not save project", exc)
            return
        self.log_panel.ok(f"Project saved to {path}")
        self.statusBar().showMessage(f"Project saved to {path}")

    def open_project_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open Project", "", PROJECT_FILTER)
        if not path:
            return
        from app_io.project_io import load_project
        try:
            doc = load_project(path)
        except Exception as exc:  # noqa: BLE001
            self._show_unexpected_error("Could not open project", exc)
            return

        self.params_panel.set_parameters(doc["parameters"])
        if doc["source_image"] and Path(doc["source_image"]).exists():
            self.load_image_path(doc["source_image"])
        else:
            self._show_error("Project's source image was not found on disk. "
                              "Parameters were restored; open the image manually.")
            return

        self.session.zero_point = doc["zero_point"]
        self.session.ridge = doc["ridge"]
        self.session.fit = doc["fit"]
        self.session.species_scores = doc["species_scores"]
        self.session.spectrum = doc["spectrum"]

        if self.session.zero_point:
            self.results_panel.update_zero_point(self.session.zero_point)
        if self.session.fit:
            self.results_panel.update_fit(self.session.fit)
        if self.session.species_scores:
            self._species_colors = species_color_map(self.params_panel.get_parameters().species)
            self.species_panel.set_scores(self.session.species_scores)
        if self.session.spectrum:
            self.results_panel.update_energy(self.session.spectrum)
            self.spectrum_panel.set_spectrum(self.session.spectrum)
        self._refresh_overlays()
        self.log_panel.ok(f"Project loaded from {path}")

    # =====================================================================
    # Export / Batch / Validation
    # =====================================================================
    def export_dialog(self):
        if self.session.fit is None or not self.session.fit.success:
            self._show_error("Run the analysis (through a successful Fit) before exporting.")
            return
        result = self.session.to_result()
        dlg = ExportDialog(self.session.raw_gray, self.session.signal, result,
                            self.params_panel.get_parameters(),
                            default_dir=str(Path(self.session.filepath).parent),
                            selected_species_labels=self.species_panel.visible_labels(),
                            colormap=self.colormap_combo.currentText(),
                            parent=self)
        dlg.exec()

    def _export_spectrum_csv(self):
        self.export_dialog()

    def _export_spectrum_figure(self):
        self.export_dialog()

    def open_batch_dialog(self):
        params = self.params_panel.get_parameters()
        dlg = BatchDialog(params, parent=self)
        dlg.exec()

    def open_validation_dialog(self):
        if self.session.fit is None or not self.session.fit.success:
            self._show_error("Run the analysis (through a successful Fit) before validating.")
            return
        result = self.session.to_result()
        dlg = ValidationDialog(result, parent=self)
        dlg.exec()

    def open_fit_diagnostics(self):
        if self.session.fit is None or not self.session.fit.success or self.session.ridge is None:
            self._show_error("Fit the proton parabola first.")
            return
        dlg = FitDiagnosticsDialog(self.session.fit, self.session.ridge,
                                    self.params_panel.get_parameters(), parent=self)
        dlg.exec()

    def show_about(self):
        QtWidgets.QMessageBox.about(
            self, "About Thomson Parabola Analyzer",
            "<h3>Thomson Parabola Analyzer</h3>"
            "<p>A professional desktop application for automatic, physics-based analysis "
            "of Image-Plate Thomson-Parabola spectrometer scans.</p>"
            "<p>V3: the proton (H\u207a) trajectory is selected by a physics-guided search "
            "that compares theoretical H\u207a curves directly against image evidence "
            "(SNR \u00d7 coverage \u00d7 continuity) -- never by picking the brightest or "
            "longest image component. See README.md for details.</p>")

    # =====================================================================
    # Error helpers
    # =====================================================================
    def _show_error(self, message: str):
        self.log_panel.error(message)
        QtWidgets.QMessageBox.warning(self, "Cannot continue", message)

    def _show_unexpected_error(self, title: str, exc: Exception):
        tb = traceback.format_exc()
        self.log_panel.error(f"{title}: {exc}")
        self.log_panel.error(tb)
        QtWidgets.QMessageBox.critical(self, title, f"{exc}\n\nSee the Log panel for details.")
