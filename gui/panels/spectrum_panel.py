"""
gui.panels.spectrum_panel
===========================
Interactive proton energy spectrum plot (spec item 14): hover readout of
(energy, PSL/MeV, raw PSL/pixel), linear/log Y toggle, reset view, and
Emin/Emax/Epeak readouts. Export (CSV/figure) buttons emit signals the
main window connects to app_io.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets


class SpectrumPanel(QtWidgets.QWidget):

    exportCsvRequested = QtCore.Signal()
    exportFigureRequested = QtCore.Signal()
    extractRequested = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._energy = np.array([])
        self._psl_per_mev = np.array([])
        self._psl_raw = np.array([])

        v = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        self.extract_btn = QtWidgets.QPushButton("Extract Energy Spectrum")
        self.extract_btn.setObjectName("primaryAction")
        self.log_check = QtWidgets.QCheckBox("Log Y")
        self.log_check.setChecked(True)
        self.reset_view_btn = QtWidgets.QPushButton("Reset View")
        self.export_csv_btn = QtWidgets.QPushButton("Export CSV")
        self.export_fig_btn = QtWidgets.QPushButton("Export Figure")
        top.addWidget(self.extract_btn)
        top.addStretch(1)
        top.addWidget(self.log_check)
        top.addWidget(self.reset_view_btn)
        top.addWidget(self.export_csv_btn)
        top.addWidget(self.export_fig_btn)
        v.addLayout(top)

        readout = QtWidgets.QHBoxLayout()
        self.emin_label = QtWidgets.QLabel("E min: --")
        self.emax_label = QtWidgets.QLabel("E max: --")
        self.epeak_label = QtWidgets.QLabel("E peak: --")
        for lbl in (self.emin_label, self.emax_label, self.epeak_label):
            lbl.setObjectName("valueLabel")
            readout.addWidget(lbl)
        readout.addStretch(1)
        v.addLayout(readout)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("#ffffff")
        self.plot_widget.setLabel("bottom", "Kinetic energy", units="MeV")
        self.plot_widget.setLabel("left", "PSL / MeV")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self.curve = self.plot_widget.plot([], [], pen=pg.mkPen("#2f6fb0", width=1.5))
        self.hover_marker = pg.ScatterPlotItem(size=8, brush=pg.mkBrush("#c9791f"))
        self.plot_widget.addItem(self.hover_marker)
        v.addWidget(self.plot_widget, 1)

        self.hover_label = QtWidgets.QLabel("Hover the plot to inspect a point")
        self.hover_label.setStyleSheet("color:#5b6b82;")
        v.addWidget(self.hover_label)

        self.plot_widget.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.log_check.toggled.connect(self._apply_log_mode)
        self.reset_view_btn.clicked.connect(lambda: self.plot_widget.autoRange())
        self.extract_btn.clicked.connect(self.extractRequested)
        self.export_csv_btn.clicked.connect(self.exportCsvRequested)
        self.export_fig_btn.clicked.connect(self.exportFigureRequested)

    def set_spectrum(self, spectrum):
        self._energy = np.asarray(spectrum.energy_mev)
        self._psl_per_mev = np.asarray(spectrum.psl_per_mev)
        self._psl_raw = np.asarray(spectrum.psl_raw)
        self._redraw()

        def fmt(x):
            return "--" if x != x else f"{x:.3f} MeV"
        self.emin_label.setText(f"E min: {fmt(spectrum.e_min)}")
        self.emax_label.setText(f"E max: {fmt(spectrum.e_max)}")
        self.epeak_label.setText(f"E peak: {fmt(spectrum.e_peak)}")

    def _redraw(self):
        y = self._psl_per_mev
        if self.log_check.isChecked():
            y = np.log10(np.maximum(y, 1e-6))
            self.plot_widget.setLabel("left", "log\u2081\u2080(PSL / MeV)")
        else:
            self.plot_widget.setLabel("left", "PSL / MeV")
        self.curve.setData(self._energy, y)
        if len(self._energy) > 0:
            self.plot_widget.autoRange()

    def _apply_log_mode(self, _checked):
        self._redraw()

    def _on_mouse_moved(self, scene_pos):
        if len(self._energy) == 0:
            return
        view_pos = self.plot_widget.plotItem.vb.mapSceneToView(scene_pos)
        x = view_pos.x()
        idx = int(np.argmin(np.abs(self._energy - x)))
        e = self._energy[idx]
        p_mev = self._psl_per_mev[idx]
        p_raw = self._psl_raw[idx]
        y_plot = np.log10(max(p_mev, 1e-6)) if self.log_check.isChecked() else p_mev
        self.hover_marker.setData([e], [y_plot])
        self.hover_label.setText(
            f"E = {e:.3f} MeV    PSL/MeV = {p_mev:.4g}    PSL raw/pixel = {p_raw:.4g}")

    def clear(self):
        self._energy = np.array([])
        self._psl_per_mev = np.array([])
        self._psl_raw = np.array([])
        self.curve.setData([], [])
        self.hover_marker.setData([], [])
        self.emin_label.setText("E min: --")
        self.emax_label.setText("E max: --")
        self.epeak_label.setText("E peak: --")
