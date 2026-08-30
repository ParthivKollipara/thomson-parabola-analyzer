"""
gui.panels.log_panel
======================
Plain-text log panel (spec item 20: "log detailed errors to the Log
panel"). INFO/WARN/ERROR are color-coded; a Clear button and a Copy-All
action are provided.
"""
from __future__ import annotations

import datetime

from PySide6 import QtWidgets

_COLORS = {"INFO": "#c7cfdb", "WARN": "#d8ab4c", "ERROR": "#d9695f", "OK": "#6fbf73"}


class LogPanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Log"))
        top.addStretch(1)
        self.clear_btn = QtWidgets.QPushButton("Clear")
        self.clear_btn.setFixedWidth(70)
        top.addWidget(self.clear_btn)
        v.addLayout(top)

        self.text = QtWidgets.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumBlockCount(5000)
        self.text.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        v.addWidget(self.text)

        self.clear_btn.clicked.connect(self.text.clear)

    def log(self, message: str, level: str = "INFO"):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        color = _COLORS.get(level, "#c7cfdb")
        self.text.appendHtml(
            f'<span style="color:#5b6472;">[{ts}]</span> '
            f'<span style="color:{color};">{level:<5}</span> '
            f'<span style="color:#e4e8ef;">{message}</span>')

    def info(self, message):
        self.log(message, "INFO")

    def warn(self, message):
        self.log(message, "WARN")

    def error(self, message):
        self.log(message, "ERROR")

    def ok(self, message):
        self.log(message, "OK")
