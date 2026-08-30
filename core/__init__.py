"""
core - UI-independent scientific backend for the Thomson Parabola Analyzer.

Every function in this package is a faithful, modularized port of the
reference pipeline (fitting_v2.py). Nothing in this package imports Qt,
pyqtgraph, or any GUI toolkit -- it is fully unit-testable and usable from
a plain Python / batch script, exactly like the original script was.
"""
