"""
gui.widgets.collapsible_box
============================
A simple collapsible/expandable section (a "disclosure triangle" box),
used to keep the Advanced parameter panels out of the way until needed.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


class CollapsibleBox(QtWidgets.QWidget):
    def __init__(self, title: str = "", start_expanded: bool = False, parent=None):
        super().__init__(parent)

        self.toggle_button = QtWidgets.QToolButton(text=title, checkable=True,
                                                     checked=start_expanded)
        self.toggle_button.setStyleSheet(
            "QToolButton { border: none; font-weight: 600; color: #9fb4cc; }")
        self.toggle_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(QtCore.Qt.DownArrow if start_expanded
                                         else QtCore.Qt.RightArrow)
        self.toggle_button.clicked.connect(self._on_toggled)

        self.content_area = QtWidgets.QWidget()
        self.content_area.setVisible(start_expanded)
        self.content_layout = QtWidgets.QVBoxLayout(self.content_area)
        self.content_layout.setContentsMargins(12, 4, 4, 8)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toggle_button)
        layout.addWidget(self.content_area)

    def _on_toggled(self, checked: bool):
        self.toggle_button.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        self.content_area.setVisible(checked)

    def setContentLayout(self, layout):
        # Replace the placeholder layout with the caller's populated one.
        QtWidgets.QWidget().setLayout(self.content_area.layout())
        self.content_area.setLayout(layout)
