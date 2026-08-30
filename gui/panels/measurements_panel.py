"""
gui.panels.measurements_panel
================================
Running list of interactive measurements (point / distance / angle), each
shown in pixels and, where a pixel size is known, physical units (spec
item 19). Supports copy-to-clipboard and clear.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


class MeasurementsPanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Measurements"))
        top.addStretch(1)
        self.copy_btn = QtWidgets.QPushButton("Copy Selected")
        self.clear_btn = QtWidgets.QPushButton("Clear")
        top.addWidget(self.copy_btn)
        top.addWidget(self.clear_btn)
        v.addLayout(top)

        self.list = QtWidgets.QListWidget()
        v.addWidget(self.list)

        self.copy_btn.clicked.connect(self._copy_selected)
        self.clear_btn.clicked.connect(self.list.clear)

    def add_point(self, x, y, pixel_size_m=None):
        text = f"Point: ({x:.2f}, {y:.2f}) px"
        if pixel_size_m:
            text += f"   |   ({x * pixel_size_m * 1e3:.4f}, {y * pixel_size_m * 1e3:.4f}) mm"
        self.list.addItem(text)
        self.list.scrollToBottom()

    def add_line(self, x1, y1, x2, y2, pixel_size_m=None):
        dist_px = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        text = f"Distance: {dist_px:.2f} px  (({x1:.1f},{y1:.1f}) \u2192 ({x2:.1f},{y2:.1f}))"
        if pixel_size_m:
            text += f"   |   {dist_px * pixel_size_m * 1e3:.4f} mm"
        self.list.addItem(text)
        self.list.scrollToBottom()

    def add_angle(self, Ax, Ay, Bx, By, Cx, Cy, angle_deg):
        text = (f"Angle at ({Bx:.1f},{By:.1f}): {angle_deg:.2f}\u00b0   "
                f"(A=({Ax:.1f},{Ay:.1f}), C=({Cx:.1f},{Cy:.1f}))")
        self.list.addItem(text)
        self.list.scrollToBottom()

    def _copy_selected(self):
        items = self.list.selectedItems() or ([self.list.item(self.list.count() - 1)]
                                                if self.list.count() else [])
        if not items:
            return
        text = "\n".join(i.text() for i in items if i is not None)
        QtWidgets.QApplication.clipboard().setText(text)
