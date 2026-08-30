"""
gui.dialogs.validation_dialog
================================
Validation mode (spec item 25): load a `combined_summary.csv` produced by
the ORIGINAL fitting_v2.py script (its `main()` already writes exactly
this file), find the row matching the currently loaded image's filename,
and show a side-by-side diff against the current session's results:
zero X/Y, rotation, fitted E, RMS, Emin/Emax/Epeak, ridge count, trace
direction, and top species.

This lets you directly answer "does the new software reproduce the old
script's numbers for this shot" without re-deriving anything by hand.
"""
from __future__ import annotations

import csv
from pathlib import Path

from PySide6 import QtWidgets

from core.models import AnalysisResult


class ValidationDialog(QtWidgets.QDialog):
    def __init__(self, result: AnalysisResult, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Validate Against Reference Script")
        self.resize(640, 420)
        self.result = result

        v = QtWidgets.QVBoxLayout(self)

        row = QtWidgets.QHBoxLayout()
        self.path_edit = QtWidgets.QLineEdit()
        self.browse_btn = QtWidgets.QPushButton("Load combined_summary.csv\u2026")
        row.addWidget(self.path_edit, 1)
        row.addWidget(self.browse_btn)
        v.addLayout(row)

        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Quantity", "Reference script", "This software",
                                                "Difference"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        v.addWidget(self.table, 1)

        self.status_label = QtWidgets.QLabel(
            "Select the reference script's combined_summary.csv output file to compare "
            "against the currently loaded shot's results.")
        self.status_label.setWordWrap(True)
        v.addWidget(self.status_label)

        close_btn = QtWidgets.QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        v.addWidget(close_btn, 0)

        self.browse_btn.clicked.connect(self._load_csv)

    def _load_csv(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select combined_summary.csv", "", "CSV files (*.csv)")
        if not path:
            return
        self.path_edit.setText(path)

        target_name = Path(self.result.filepath).name
        row = None
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    if r.get("file") == target_name:
                        row = r
                        break
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Could not read file", str(exc))
            return

        if row is None:
            self.status_label.setText(
                f"No row for '{target_name}' found in this CSV. Check that the reference "
                f"script was run on the same file and that 'file' column matches exactly.")
            self.table.setRowCount(0)
            return

        top_species = next((d for d in self.result.species_scores if d.score > 0), None)
        fit = self.result.fit
        spec = self.result.spectrum

        pairs = [
            ("Zero X (px)", row.get("zero_x_px"), f"{fit.x0:.2f}"),
            ("Zero Y (px)", row.get("zero_y_px"), f"{fit.y0:.2f}"),
            ("Rotation (deg)", row.get("rotation_deg"), f"{fit.rotation_deg:.3f}"),
            ("E field (V/m)", row.get("E_fit_V_per_m"), f"{fit.E_field:.6e}"),
            ("Fit RMS (px)", row.get("fit_rms_px"), f"{fit.residual_rms_px:.3f}"),
            ("E min (MeV)", row.get("E_min_MeV"), f"{spec.e_min:.6f}"),
            ("E max (MeV)", row.get("E_max_MeV"), f"{spec.e_max:.6f}"),
            ("E peak (MeV)", row.get("E_peak_MeV"), f"{spec.e_peak:.6f}"),
            ("Top species", row.get("top_species"), top_species.label if top_species else "N/A"),
        ]

        self.table.setRowCount(0)
        for label, ref_val, new_val in pairs:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QtWidgets.QTableWidgetItem(label))
            self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(str(ref_val)))
            self.table.setItem(r, 2, QtWidgets.QTableWidgetItem(str(new_val)))
            diff_text = self._diff(ref_val, new_val)
            item = QtWidgets.QTableWidgetItem(diff_text)
            self.table.setItem(r, 3, item)

        self.status_label.setText(f"Compared against row for '{target_name}'.")

    @staticmethod
    def _diff(ref_val, new_val) -> str:
        try:
            rv, nv = float(ref_val), float(new_val)
            if rv == 0:
                return "n/a"
            pct = 100.0 * (nv - rv) / abs(rv)
            return f"{pct:+.2f} %"
        except (TypeError, ValueError):
            return "match" if str(ref_val) == str(new_val) else "differs"
