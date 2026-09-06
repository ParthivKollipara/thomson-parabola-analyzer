"""
gui.dialogs.batch_dialog
==========================
Batch processing dialog (spec item 18). Selects a folder or a list of
files, an output directory, and runs `workers.batch_worker.BatchWorker` on
a QThread so the GUI stays responsive. Shows a progress bar, a live
per-file status table, and a Cancel button. Uses the exact same
`core.pipeline.analyze_image` backend as single-shot analysis.

Batch exports use the EXACT SAME AnalysisParameters.geometry object
used for the analysis. This prevents exported theoretical curves from
silently falling back to default geometry values such as B = 0.58 T
when the user selected a different magnetic field in the Advanced tab.
"""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from app_io.csv_io import save_all_csv, save_combined_batch_csv
from app_io.export import export_all_figures
from core import image_processing as ip
from core.models import AnalysisParameters
from workers.batch_worker import make_batch_thread


TIFF_GLOBS = (
    "*.tif",
    "*.TIF",
    "*.tiff",
    "*.TIFF",
)


class BatchDialog(QtWidgets.QDialog):

    def __init__(
        self,
        params: AnalysisParameters,
        parent=None,
    ):
        super().__init__(parent)

        self.setWindowTitle(
            "Batch Processing"
        )

        self.resize(
            720,
            520,
        )

        self.params = params
        self.files = []
        self.output_dir = None
        self.thread = None
        self.worker = None
        self.results = []

        v = QtWidgets.QVBoxLayout(
            self
        )

        # =========================================================
        # File selection
        # =========================================================

        src_row = QtWidgets.QHBoxLayout()

        self.folder_btn = QtWidgets.QPushButton(
            "Select Folder…"
        )

        self.files_btn = QtWidgets.QPushButton(
            "Select Files…"
        )

        self.file_count_label = QtWidgets.QLabel(
            "0 files selected"
        )

        src_row.addWidget(
            self.folder_btn
        )

        src_row.addWidget(
            self.files_btn
        )

        src_row.addStretch(
            1
        )

        src_row.addWidget(
            self.file_count_label
        )

        v.addLayout(
            src_row
        )

        # =========================================================
        # Output selection
        # =========================================================

        out_row = QtWidgets.QHBoxLayout()

        self.output_btn = QtWidgets.QPushButton(
            "Output Folder…"
        )

        self.output_label = QtWidgets.QLabel(
            "(not set)"
        )

        self.output_label.setStyleSheet(
            "color:#8b97ab;"
        )

        self.export_figs_check = QtWidgets.QCheckBox(
            "Also export figures (PNG)"
        )

        out_row.addWidget(
            self.output_btn
        )

        out_row.addWidget(
            self.output_label,
            1
        )

        v.addLayout(
            out_row
        )

        v.addWidget(
            self.export_figs_check
        )

        # =========================================================
        # Per-file table
        # =========================================================

        self.table = QtWidgets.QTableWidget(
            0,
            3,
        )

        self.table.setHorizontalHeaderLabels([
            "File",
            "Status",
            "Detail",
        ])

        self.table.horizontalHeader().setStretchLastSection(
            True
        )

        self.table.verticalHeader().setVisible(
            False
        )

        v.addWidget(
            self.table,
            1,
        )

        # =========================================================
        # Progress bar
        # =========================================================

        self.progress = QtWidgets.QProgressBar()

        v.addWidget(
            self.progress
        )

        # =========================================================
        # Bottom controls
        # =========================================================

        btn_row = QtWidgets.QHBoxLayout()

        self.run_btn = QtWidgets.QPushButton(
            "Run All"
        )

        self.run_btn.setObjectName(
            "primaryAction"
        )

        self.cancel_btn = QtWidgets.QPushButton(
            "Cancel"
        )

        self.cancel_btn.setEnabled(
            False
        )

        self.close_btn = QtWidgets.QPushButton(
            "Close"
        )

        self.summary_label = QtWidgets.QLabel(
            ""
        )

        btn_row.addWidget(
            self.run_btn
        )

        btn_row.addWidget(
            self.cancel_btn
        )

        btn_row.addStretch(
            1
        )

        btn_row.addWidget(
            self.summary_label
        )

        btn_row.addWidget(
            self.close_btn
        )

        v.addLayout(
            btn_row
        )

        # =========================================================
        # Signals
        # =========================================================

        self.folder_btn.clicked.connect(
            self._select_folder
        )

        self.files_btn.clicked.connect(
            self._select_files
        )

        self.output_btn.clicked.connect(
            self._select_output
        )

        self.run_btn.clicked.connect(
            self._run
        )

        self.cancel_btn.clicked.connect(
            self._cancel
        )

        self.close_btn.clicked.connect(
            self.close
        )

    # =====================================================================
    # Selection
    # =====================================================================

    def _select_folder(self):

        d = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select folder of TIFFs",
        )

        if not d:
            return

        found = set()

        for pattern in TIFF_GLOBS:
            found.update(
                Path(d).glob(pattern)
            )

        self.files = sorted(
            found,
            key=lambda p: p.name.lower(),
        )

        self._refresh_table()

    def _select_files(self):

        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select TIFF files",
            "",
            "TIFF images (*.tif *.tiff *.TIF *.TIFF)",
        )

        if not files:
            return

        self.files = [
            Path(f)
            for f in files
        ]

        self._refresh_table()

    def _select_output(self):

        d = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select output folder",
        )

        if d:

            self.output_dir = Path(
                d
            )

            self.output_label.setText(
                str(self.output_dir)
            )

    def _refresh_table(self):

        self.file_count_label.setText(
            f"{len(self.files)} file(s) selected"
        )

        self.table.setRowCount(
            0
        )

        for f in self.files:

            row = self.table.rowCount()

            self.table.insertRow(
                row
            )

            self.table.setItem(
                row,
                0,
                QtWidgets.QTableWidgetItem(
                    f.name
                ),
            )

            self.table.setItem(
                row,
                1,
                QtWidgets.QTableWidgetItem(
                    "Pending"
                ),
            )

            self.table.setItem(
                row,
                2,
                QtWidgets.QTableWidgetItem(
                    ""
                ),
            )

    # =====================================================================
    # Run
    # =====================================================================

    def _run(self):

        if not self.files:

            QtWidgets.QMessageBox.warning(
                self,
                "No files",
                "Select a folder or files first.",
            )

            return

        if self.output_dir is None:

            QtWidgets.QMessageBox.warning(
                self,
                "No output folder",
                "Select an output folder first.",
            )

            return

        self.results = []

        self.run_btn.setEnabled(
            False
        )

        self.cancel_btn.setEnabled(
            True
        )

        self.progress.setValue(
            0
        )

        self.progress.setMaximum(
            len(self.files)
        )

        self.summary_label.setText(
            ""
        )

        self.thread, self.worker = make_batch_thread(
            self.files,
            self.params,
        )

        self.worker.fileStarted.connect(
            self._on_file_started
        )

        self.worker.fileFinished.connect(
            self._on_file_finished
        )

        self.worker.fileFailed.connect(
            self._on_file_failed
        )

        self.worker.progress.connect(
            self._on_progress
        )

        self.worker.finished.connect(
            self._on_finished
        )

        self.thread.start()

    def _cancel(self):

        if self.worker is not None:
            self.worker.cancel()

        self.cancel_btn.setEnabled(
            False
        )

    # =====================================================================
    # Worker callbacks
    # =====================================================================

    def _on_file_started(
        self,
        idx,
        name,
    ):
        self.table.setItem(
            idx,
            1,
            QtWidgets.QTableWidgetItem(
                "Running…"
            ),
        )

    def _on_file_finished(
        self,
        idx,
        name,
        result,
    ):
        self.results.append(
            result
        )

        self.table.setItem(
            idx,
            1,
            QtWidgets.QTableWidgetItem(
                "OK"
            ),
        )

        self.table.item(
            idx,
            1,
        ).setForeground(
            QtCore.Qt.green
        )

        top = next(
            (
                d
                for d in result.species_scores
                if d.score > 0
            ),
            None,
        )

        detail = (
            f"E={result.fit.E_field:.3e} V/m, "
            f"RMS={result.fit.residual_rms_px:.2f} px"
        )

        if top:
            detail += (
                f", top={top.label}"
            )

        self.table.setItem(
            idx,
            2,
            QtWidgets.QTableWidgetItem(
                detail
            ),
        )

        try:

            # -----------------------------------------------------
            # CSV output
            # -----------------------------------------------------

            save_all_csv(
                result,
                self.output_dir,
            )

            # -----------------------------------------------------
            # Figure output
            # -----------------------------------------------------

            if self.export_figs_check.isChecked():

                raw_gray, signal, _ = (
                    ip.load_signal_image(
                        result.filepath,
                        self.params.flip_vertical,
                        self.params.flip_horizontal,
                        self.params.polarity_mode,
                    )
                )

                # IMPORTANT:
                # Pass the exact geometry object used by the analysis.
                # This prevents export_all_figures() from falling back
                # to GeometryParameters() defaults such as B = 0.58 T.
                export_all_figures(
                    raw_gray,
                    signal,
                    result,
                    self.params.species,
                    self.output_dir,
                    fmt="png",
                    dpi=200,
                    energy_max_mev=(
                        self.params.spectrum.energy_max_mev
                    ),
                    geometry=self.params.geometry,
                )

        except Exception as exc:  # noqa: BLE001

            self.table.setItem(
                idx,
                2,
                QtWidgets.QTableWidgetItem(
                    f"Analyzed, export failed: {exc}"
                ),
            )

    def _on_file_failed(
        self,
        idx,
        name,
        message,
    ):

        self.table.setItem(
            idx,
            1,
            QtWidgets.QTableWidgetItem(
                "FAILED"
            ),
        )

        self.table.item(
            idx,
            1,
        ).setForeground(
            QtCore.Qt.red
        )

        self.table.setItem(
            idx,
            2,
            QtWidgets.QTableWidgetItem(
                message
            ),
        )

    def _on_progress(
        self,
        done,
        total,
    ):
        self.progress.setValue(
            done
        )

    def _on_finished(
        self,
        n_success,
        n_failed,
    ):

        self.run_btn.setEnabled(
            True
        )

        self.cancel_btn.setEnabled(
            False
        )

        self.summary_label.setText(
            f"Done: {n_success} succeeded, "
            f"{n_failed} failed"
        )

        if self.results:

            try:

                save_combined_batch_csv(
                    self.results,
                    self.output_dir,
                )

            except Exception:
                pass

        if self.thread is not None:

            self.thread.quit()

            self.thread.wait()