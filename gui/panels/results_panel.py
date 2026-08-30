"""
gui.panels.results_panel
==========================
Read-only results dashboard (spec item 15): Image / Zero Point / Ridge /
Fit / Energy sections, each a grid of value labels updated as each
analysis stage completes. Purely presentational -- takes whatever it is
given (`update_image`, `update_zero_point`, ...), does not touch `core`.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


def _value_row(grid: QtWidgets.QGridLayout, row: int, label_text: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(label_text)
    label.setStyleSheet("color:#8b97ab;")
    value = QtWidgets.QLabel("--")
    value.setObjectName("valueLabel")
    value.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
    grid.addWidget(label, row, 0)
    grid.addWidget(value, row, 1)
    return value


class ResultsPanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)

        content = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(content)
        v.setAlignment(QtCore.Qt.AlignTop)

        # --- Image ---
        grp = QtWidgets.QGroupBox("Image")
        g = QtWidgets.QGridLayout(grp)
        self.v_filename = _value_row(g, 0, "File")
        self.v_resolution = _value_row(g, 1, "Resolution")
        self.v_polarity = _value_row(g, 2, "Polarity")
        v.addWidget(grp)

        # --- Zero point ---
        grp = QtWidgets.QGroupBox("Zero Point")
        g = QtWidgets.QGridLayout(grp)
        self.v_zero_x = _value_row(g, 0, "X")
        self.v_zero_y = _value_row(g, 1, "Y")
        self.v_zero_conf = _value_row(g, 2, "Confidence")
        v.addWidget(grp)

        # --- Proton Search (V3: physics-guided candidate search) ---
        grp = QtWidgets.QGroupBox("Proton Search")
        g = QtWidgets.QGridLayout(grp)
        self.v_search_dir = _value_row(g, 0, "Direction")
        self.v_search_score = _value_row(g, 1, "Score")
        self.v_search_coverage = _value_row(g, 2, "Coverage")
        self.v_search_continuity = _value_row(g, 3, "Continuity")
        self.v_search_snr = _value_row(g, 4, "Mean SNR")
        self.v_search_n = _value_row(g, 5, "Refinement points")
        v.addWidget(grp)

        # --- Fit ---
        grp = QtWidgets.QGroupBox("Fit")
        g = QtWidgets.QGridLayout(grp)
        self.v_fit_e = _value_row(g, 0, "E field")
        self.v_fit_rot = _value_row(g, 1, "Rotation")
        self.v_fit_rms = _value_row(g, 2, "RMS\u27c2 residual")
        self.v_fit_success = _value_row(g, 3, "Converged")
        self.v_fit_reason = _value_row(g, 4, "Failure reason")
        v.addWidget(grp)

        # --- Energy ---
        grp = QtWidgets.QGroupBox("Energy")
        g = QtWidgets.QGridLayout(grp)
        self.v_e_min = _value_row(g, 0, "E min")
        self.v_e_max = _value_row(g, 1, "E max")
        self.v_e_peak = _value_row(g, 2, "E peak")
        v.addWidget(grp)

        v.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        outer.addWidget(scroll)

    # -- update API ---------------------------------------------------------
    def update_image(self, filename: str, shape, polarity: str):
        self.v_filename.setText(filename)
        self.v_resolution.setText(f"{shape[1]} \u00d7 {shape[0]} px")
        self.v_polarity.setText(polarity)

    def update_zero_point(self, zp):
        self.v_zero_x.setText(f"{zp.x:.2f} px")
        self.v_zero_y.setText(f"{zp.y:.2f} px")
        conf = "n/a" if zp.confidence != zp.confidence else f"{zp.confidence:.3g}"
        self.v_zero_conf.setText(conf)

    def update_search(self, search):
        self.v_search_dir.setText(search.direction or "--")
        self.v_search_score.setText(f"{search.score:.3g}")
        self.v_search_coverage.setText(f"{search.coverage:.2f}")
        self.v_search_continuity.setText(f"{search.continuity:.2f}")
        self.v_search_snr.setText(f"{search.mean_snr:.2f}")
        self.v_search_n.setText(str(len(search.x)))

    def update_fit(self, fit):
        if fit.success:
            self.v_fit_e.setText(f"{fit.E_field:.4e} V/m")
            self.v_fit_rot.setText(f"{fit.rotation_deg:+.3f}\u00b0")
            self.v_fit_rms.setText(f"{fit.residual_rms_px:.3f} px")
        else:
            self.v_fit_e.setText("--")
            self.v_fit_rot.setText("--")
            self.v_fit_rms.setText("--")
        self.v_fit_success.setText("Yes" if fit.success else "FAILED")
        color = "#6fbf73" if fit.success else "#d9695f"
        self.v_fit_success.setStyleSheet(f"color:{color}; font-weight:600;")
        self.v_fit_reason.setText(fit.failure_reason if not fit.success else "--")

    def update_energy(self, spectrum):
        def fmt(x):
            return "--" if x != x else f"{x:.3f} MeV"
        self.v_e_min.setText(fmt(spectrum.e_min))
        self.v_e_max.setText(fmt(spectrum.e_max))
        self.v_e_peak.setText(fmt(spectrum.e_peak))

    def clear(self):
        for lbl in (self.v_filename, self.v_resolution, self.v_polarity, self.v_zero_x,
                    self.v_zero_y, self.v_zero_conf, self.v_search_dir, self.v_search_score,
                    self.v_search_coverage, self.v_search_continuity, self.v_search_snr,
                    self.v_search_n, self.v_fit_e, self.v_fit_rot, self.v_fit_rms,
                    self.v_fit_success, self.v_fit_reason, self.v_e_min, self.v_e_max,
                    self.v_e_peak):
            lbl.setText("--")
            lbl.setStyleSheet("")
