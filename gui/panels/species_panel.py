"""
gui.panels.species_panel
==========================
Species ranking table: label / Z / A / score / coverage / continuity /
mean SNR / peak SNR / rank, with show/hide checkboxes driving the overlay
curves drawn on the ImageViewer, Select All / Deselect All / Top-N
controls, and (V3) a per-row "Style..." button opening the curve display
editor (color / line width / solid-dashed-dotted / displayed X-range /
label position) for that species -- including the "H+" row, which also
controls the final proton fit curve's appearance.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


class SpeciesPanel(QtWidgets.QWidget):

    visibilityChanged = QtCore.Signal()   # emitted whenever a checkbox toggles
    detectRequested = QtCore.Signal()
    styleEditRequested = QtCore.Signal(str)   # species label

    COLUMNS = ["Show", "Rank", "Label", "Z", "A", "Score", "Coverage", "Continuity",
               "Mean SNR", "Peak SNR", "Style"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scores = []

        v = QtWidgets.QVBoxLayout(self)

        top_row = QtWidgets.QHBoxLayout()
        self.detect_btn = QtWidgets.QPushButton("Detect / Rank Species")
        self.detect_btn.setObjectName("primaryAction")
        top_row.addWidget(self.detect_btn)
        top_row.addStretch(1)
        v.addLayout(top_row)

        btn_row = QtWidgets.QHBoxLayout()
        self.select_all_btn = QtWidgets.QPushButton("Show All")
        self.deselect_all_btn = QtWidgets.QPushButton("Hide All")
        self.top3_btn = QtWidgets.QPushButton("Top 3 Only")
        btn_row.addWidget(self.select_all_btn)
        btn_row.addWidget(self.deselect_all_btn)
        btn_row.addWidget(self.top3_btn)
        btn_row.addStretch(1)
        v.addLayout(btn_row)

        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        v.addWidget(self.table)

        self.detect_btn.clicked.connect(self.detectRequested)
        self.select_all_btn.clicked.connect(lambda: self._set_all_visible(True))
        self.deselect_all_btn.clicked.connect(lambda: self._set_all_visible(False))
        self.top3_btn.clicked.connect(self._show_top3)
        # Connected ONCE here (not inside set_scores(), which would stack a
        # new connection -- and a new visibilityChanged emission -- on every
        # refresh).
        self.table.itemChanged.connect(self._on_item_changed)

    def set_scores(self, scores):
        self._scores = list(scores)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for d in self._scores:
            row = self.table.rowCount()
            self.table.insertRow(row)

            chk = QtWidgets.QTableWidgetItem()
            chk.setFlags((chk.flags() | QtCore.Qt.ItemIsUserCheckable) & ~QtCore.Qt.ItemIsEditable)
            chk.setCheckState(QtCore.Qt.Checked if d.score > 0 else QtCore.Qt.Unchecked)
            self.table.setItem(row, 0, chk)

            values = [str(d.rank), d.label, str(d.Z), str(d.A), f"{d.score:.4g}",
                      f"{d.coverage:.3f}", f"{d.continuity:.3f}", f"{d.mean_snr:.3f}",
                      f"{d.peak_snr:.3f}"]
            for col, val in enumerate(values, start=1):
                item = QtWidgets.QTableWidgetItem(val)
                item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
                if d.score <= 0:
                    item.setForeground(QtCore.Qt.gray)
                self.table.setItem(row, col, item)

            style_btn = QtWidgets.QPushButton("Style\u2026")
            style_btn.setFixedWidth(70)
            style_btn.clicked.connect(lambda _checked=False, lbl=d.label: self.styleEditRequested.emit(lbl))
            self.table.setCellWidget(row, len(self.COLUMNS) - 1, style_btn)

        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        self.visibilityChanged.emit()

    def _on_item_changed(self, item):
        if item.column() == 0:
            self.visibilityChanged.emit()

    def _set_all_visible(self, visible: bool):
        state = QtCore.Qt.Checked if visible else QtCore.Qt.Unchecked
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            self.table.item(row, 0).setCheckState(state)
        self.table.blockSignals(False)
        self.visibilityChanged.emit()

    def _show_top3(self):
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            rank = int(self.table.item(row, 1).text())
            self.table.item(row, 0).setCheckState(
                QtCore.Qt.Checked if rank <= 3 else QtCore.Qt.Unchecked)
        self.table.blockSignals(False)
        self.visibilityChanged.emit()

    def visible_labels(self) -> set:
        labels = set()
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.checkState() == QtCore.Qt.Checked:
                labels.add(self.table.item(row, 2).text())
        return labels

    def clear(self):
        self._scores = []
        self.table.setRowCount(0)
