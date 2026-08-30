"""
gui.dialogs.fit_diagnostics_dialog
=====================================
Shows the fit transparently (spec item 12): RMS, E, rotation, N points,
success flag, bounds, and a residual histogram + residual-vs-x plot
computed by re-evaluating the theoretical curve at the measured ridge
points.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from core.models import AnalysisParameters, FitResult, GeometryParameters, RidgeResult
from core.physics import parabola_y_px, rotate_points_about


class FitDiagnosticsDialog(QtWidgets.QDialog):
    def __init__(self, fit: FitResult, ridge: RidgeResult, params: AnalysisParameters,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fit Diagnostics")
        self.resize(760, 560)

        v = QtWidgets.QVBoxLayout(self)

        info = QtWidgets.QGroupBox("Summary")
        form = QtWidgets.QFormLayout(info)
        form.addRow("E field:", QtWidgets.QLabel(f"{fit.E_field:.6e} V/m"))
        form.addRow("Rotation:", QtWidgets.QLabel(f"{fit.rotation_deg:+.4f}\u00b0"))
        form.addRow("Zero point used:", QtWidgets.QLabel(f"({fit.x0:.2f}, {fit.y0:.2f}) px"))
        form.addRow("Zero refined by fit:", QtWidgets.QLabel(str(fit.refine_zero)))
        form.addRow("RMS residual:", QtWidgets.QLabel(f"{fit.residual_rms_px:.4f} px"))
        form.addRow("N points:", QtWidgets.QLabel(str(fit.n_points)))
        form.addRow("Converged:", QtWidgets.QLabel("Yes" if fit.success else "FAILED"))
        form.addRow("E bounds:", QtWidgets.QLabel(
            f"[{params.fit.e_field_bounds[0]:.2e}, {params.fit.e_field_bounds[1]:.2e}] V/m"))
        form.addRow("Rotation bound:", QtWidgets.QLabel(f"\u00b1{params.fit.rotation_max_deg}\u00b0"))
        v.addWidget(info)

        residuals = self._compute_residuals(fit, ridge, params.geometry)

        plots = QtWidgets.QHBoxLayout()

        hist_widget = pg.PlotWidget(title="Residual histogram")
        hist_widget.setBackground("#ffffff")
        hist_widget.setLabel("bottom", "Residual", units="px")
        if len(residuals) > 1:
            y, x = np.histogram(residuals, bins=min(30, max(5, len(residuals) // 3)))
            hist_widget.plot(x, y, stepMode="center", fillLevel=0,
                              brush=pg.mkBrush("#7fb2e0"), pen=pg.mkPen("#2f6fb0"))
        plots.addWidget(hist_widget)

        vs_pos_widget = pg.PlotWidget(title="Residual vs. X position")
        vs_pos_widget.setBackground("#ffffff")
        vs_pos_widget.setLabel("bottom", "X", units="px")
        vs_pos_widget.setLabel("left", "Residual", units="px")
        vs_pos_widget.showGrid(x=True, y=True, alpha=0.25)
        if len(residuals) > 0:
            vs_pos_widget.plot(ridge.x, residuals, pen=None, symbol="o", symbolSize=4,
                                symbolBrush="#c9791f", symbolPen=None)
            vs_pos_widget.addLine(y=0, pen=pg.mkPen("#5b6b82", style=QtCore.Qt.DashLine))
        plots.addWidget(vs_pos_widget)

        v.addLayout(plots)

        close_btn = QtWidgets.QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        v.addWidget(close_btn, 0)

    @staticmethod
    def _compute_residuals(fit: FitResult, ridge: RidgeResult, geom: GeometryParameters):
        if len(ridge.x) == 0 or not fit.success:
            return np.array([])
        xr, yr = rotate_points_about(ridge.x, ridge.y, fit.x0, fit.y0, -fit.rotation_deg)
        y_model = parabola_y_px(xr, fit.x0, fit.y0, 1, 1, fit.E_field, geom,
                                 ridge.trace_direction or "RIGHT")
        return yr - y_model
