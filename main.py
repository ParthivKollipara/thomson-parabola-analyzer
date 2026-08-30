#!/usr/bin/env python3
"""
Thomson Parabola Analyzer -- entry point.

Run with:
    python main.py
"""
from __future__ import annotations

import sys

from PySide6 import QtWidgets

from gui import theme
from gui.main_window import MainWindow


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Thomson Parabola Analyzer")
    app.setOrganizationName("Thomson Parabola Analyzer")

    theme.apply_theme(app, theme.DEFAULT_THEME)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
