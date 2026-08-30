"""
gui.dialogs.species_style_dialog
===================================
Per-species curve DISPLAY editor: color, line thickness, solid/dashed/
dotted, the visible X-pixel range ("from/to dimensions" of the theoretical
curve), and label text/position -- for one species at a time (including
"H+", which also controls the final proton fit curve's appearance).

Deliberately NON-MODAL (`.show()`, not `.exec()`): every control applies
live via `styleChanged`, so the curve on the image updates as you drag a
slider or type a number -- this is what makes the "see the full parabola,
then narrow it down" workflow possible. The dialog stays open while you
optionally click "Pick Range on Image" and click two points directly on
the curve; MainWindow feeds the two X coordinates back via
`set_range_from_pick()`.
"""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from core.models import SpeciesStyle


class _ColorButton(QtWidgets.QPushButton):
    colorChanged = QtCore.Signal(str)

    def __init__(self, color: str = "#ffffff", parent=None):
        super().__init__(parent)
        self.setFixedSize(48, 24)
        self._color = color or "#ffffff"
        self._apply_swatch()
        self.clicked.connect(self._pick)

    def _apply_swatch(self):
        self.setStyleSheet(f"background-color:{self._color}; border:1px solid #888;")

    def color(self) -> str:
        return self._color

    def set_color(self, color: str):
        self._color = color or "#ffffff"
        self._apply_swatch()

    def _pick(self):
        initial = QtGui.QColor(self._color)
        chosen = QtWidgets.QColorDialog.getColor(initial, self, "Choose curve color")
        if chosen.isValid():
            self.set_color(chosen.name())
            self.colorChanged.emit(self._color)


class SpeciesStyleDialog(QtWidgets.QDialog):

    styleChanged = QtCore.Signal(str, object)      # label, SpeciesStyle -- apply live
    pickRangeRequested = QtCore.Signal(str)         # label -- MainWindow enters pick mode
    resetRequested = QtCore.Signal(str)             # label -- clear back to default style

    def __init__(self, label: str, style: SpeciesStyle, curve_x_bounds=None, parent=None):
        """curve_x_bounds: optional (min, max) of the currently visible
        theoretical curve, used only to pre-fill sensible Xmin/Xmax spin
        values the first time the user unchecks 'Full range' (so they start
        from the curve's actual current extent, not 0)."""
        super().__init__(parent)
        self.setWindowTitle(f"Curve Style \u2014 {label}")
        self.setModal(False)
        self.resize(380, 420)
        self.label = label
        self._curve_x_bounds = curve_x_bounds
        self._loading = True

        v = QtWidgets.QVBoxLayout(self)

        # -- appearance --
        grp_look = QtWidgets.QGroupBox("Line appearance")
        gl = QtWidgets.QFormLayout(grp_look)
        self.color_btn = _ColorButton(style.color or "#ffffff")
        gl.addRow("Color", self.color_btn)

        self.width_spin = QtWidgets.QDoubleSpinBox()
        self.width_spin.setRange(0.2, 12.0)
        self.width_spin.setSingleStep(0.1)
        self.width_spin.setDecimals(1)
        self.width_spin.setValue(style.line_width)
        gl.addRow("Thickness (px)", self.width_spin)

        self.style_combo = QtWidgets.QComboBox()
        self.style_combo.addItems(["solid", "dashed", "dotted"])
        self.style_combo.setCurrentText(style.line_style)
        gl.addRow("Line style", self.style_combo)
        v.addWidget(grp_look)

        # -- displayed X range --
        grp_range = QtWidgets.QGroupBox("Displayed curve range (X, px)")
        gr = QtWidgets.QVBoxLayout(grp_range)
        hint = QtWidgets.QLabel(
            "By default the full theoretical curve is shown. Once you can see "
            "where the real experimental trace actually falls, uncheck \u201cFull "
            "range\u201d and set From/To (or click \u201cPick Range on Image\u201d) so "
            "only that region is drawn/exported.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#6f7c91; font-size: 11px;")
        gr.addWidget(hint)

        self.full_range_check = QtWidgets.QCheckBox("Full range (no crop)")
        self.full_range_check.setChecked(style.x_min is None and style.x_max is None)
        gr.addWidget(self.full_range_check)

        range_row = QtWidgets.QHBoxLayout()
        self.x_from_spin = QtWidgets.QDoubleSpinBox()
        self.x_from_spin.setRange(-1e6, 1e6)
        self.x_from_spin.setDecimals(1)
        self.x_to_spin = QtWidgets.QDoubleSpinBox()
        self.x_to_spin.setRange(-1e6, 1e6)
        self.x_to_spin.setDecimals(1)
        default_lo, default_hi = curve_x_bounds if curve_x_bounds else (0.0, 1000.0)
        self.x_from_spin.setValue(style.x_min if style.x_min is not None else default_lo)
        self.x_to_spin.setValue(style.x_max if style.x_max is not None else default_hi)
        range_row.addWidget(QtWidgets.QLabel("From"))
        range_row.addWidget(self.x_from_spin)
        range_row.addWidget(QtWidgets.QLabel("To"))
        range_row.addWidget(self.x_to_spin)
        gr.addLayout(range_row)

        self.pick_range_btn = QtWidgets.QPushButton("Pick Range on Image (click 2 points)")
        gr.addWidget(self.pick_range_btn)
        v.addWidget(grp_range)

        # -- label --
        grp_label = QtWidgets.QGroupBox("Species label")
        gf = QtWidgets.QFormLayout(grp_label)
        self.label_visible_check = QtWidgets.QCheckBox("Show label on curve")
        self.label_visible_check.setChecked(style.label_visible)
        gf.addRow(self.label_visible_check)

        self.label_text_edit = QtWidgets.QLineEdit(style.label_text)
        self.label_text_edit.setPlaceholderText(label + "  (default)")
        gf.addRow("Custom text", self.label_text_edit)

        self.auto_pos_check = QtWidgets.QCheckBox(
            "Auto-position (right-most end of visible curve)")
        self.auto_pos_check.setChecked(style.auto_label_position)
        gf.addRow(self.auto_pos_check)

        nudge_row = QtWidgets.QHBoxLayout()
        self.label_dx_spin = QtWidgets.QDoubleSpinBox()
        self.label_dx_spin.setRange(-500, 500)
        self.label_dx_spin.setValue(style.label_dx)
        self.label_dy_spin = QtWidgets.QDoubleSpinBox()
        self.label_dy_spin.setRange(-500, 500)
        self.label_dy_spin.setValue(style.label_dy)
        nudge_row.addWidget(QtWidgets.QLabel("dx"))
        nudge_row.addWidget(self.label_dx_spin)
        nudge_row.addWidget(QtWidgets.QLabel("dy"))
        nudge_row.addWidget(self.label_dy_spin)
        gf.addRow("Auto-position nudge (px)", nudge_row)

        manual_row = QtWidgets.QHBoxLayout()
        self.label_x_spin = QtWidgets.QDoubleSpinBox()
        self.label_x_spin.setRange(-1e6, 1e6)
        self.label_x_spin.setValue(style.label_x)
        self.label_y_spin = QtWidgets.QDoubleSpinBox()
        self.label_y_spin.setRange(-1e6, 1e6)
        self.label_y_spin.setValue(style.label_y)
        manual_row.addWidget(QtWidgets.QLabel("X"))
        manual_row.addWidget(self.label_x_spin)
        manual_row.addWidget(QtWidgets.QLabel("Y"))
        manual_row.addWidget(self.label_y_spin)
        gf.addRow("Manual position (px)", manual_row)
        v.addWidget(grp_label)

        v.addStretch(1)

        btn_row = QtWidgets.QHBoxLayout()
        self.reset_btn = QtWidgets.QPushButton("Reset to Default")
        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.setObjectName("primaryAction")
        btn_row.addWidget(self.reset_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.close_btn)
        v.addLayout(btn_row)

        self._sync_range_enabled()
        self._loading = False

        # -- wiring: every change applies live --
        self.color_btn.colorChanged.connect(self._emit_change)
        self.width_spin.valueChanged.connect(self._emit_change)
        self.style_combo.currentTextChanged.connect(self._emit_change)
        self.full_range_check.toggled.connect(self._on_full_range_toggled)
        self.x_from_spin.valueChanged.connect(self._emit_change)
        self.x_to_spin.valueChanged.connect(self._emit_change)
        self.label_visible_check.toggled.connect(self._emit_change)
        self.label_text_edit.textChanged.connect(self._emit_change)
        self.auto_pos_check.toggled.connect(self._on_auto_pos_toggled)
        self.label_dx_spin.valueChanged.connect(self._emit_change)
        self.label_dy_spin.valueChanged.connect(self._emit_change)
        self.label_x_spin.valueChanged.connect(self._emit_change)
        self.label_y_spin.valueChanged.connect(self._emit_change)

        self.pick_range_btn.clicked.connect(lambda: self.pickRangeRequested.emit(self.label))
        self.reset_btn.clicked.connect(self._on_reset)
        self.close_btn.clicked.connect(self.close)

        self._sync_manual_pos_enabled()

    # ------------------------------------------------------------------
    def _sync_range_enabled(self):
        enabled = not self.full_range_check.isChecked()
        self.x_from_spin.setEnabled(enabled)
        self.x_to_spin.setEnabled(enabled)

    def _sync_manual_pos_enabled(self):
        enabled = not self.auto_pos_check.isChecked()
        self.label_x_spin.setEnabled(enabled)
        self.label_y_spin.setEnabled(enabled)
        self.label_dx_spin.setEnabled(not enabled)
        self.label_dy_spin.setEnabled(not enabled)

    def _on_full_range_toggled(self, _checked):
        self._sync_range_enabled()
        self._emit_change()

    def _on_auto_pos_toggled(self, _checked):
        self._sync_manual_pos_enabled()
        self._emit_change()

    def _on_reset(self):
        self.resetRequested.emit(self.label)
        self.close()

    def current_style(self) -> SpeciesStyle:
        full_range = self.full_range_check.isChecked()
        return SpeciesStyle(
            color=self.color_btn.color(),
            line_style=self.style_combo.currentText(),
            line_width=self.width_spin.value(),
            x_min=None if full_range else self.x_from_spin.value(),
            x_max=None if full_range else self.x_to_spin.value(),
            label_text=self.label_text_edit.text(),
            label_visible=self.label_visible_check.isChecked(),
            auto_label_position=self.auto_pos_check.isChecked(),
            label_dx=self.label_dx_spin.value(),
            label_dy=self.label_dy_spin.value(),
            label_x=self.label_x_spin.value(),
            label_y=self.label_y_spin.value(),
        )

    def _emit_change(self, *_args):
        if self._loading:
            return
        self.styleChanged.emit(self.label, self.current_style())

    def set_range_from_pick(self, x1: float, x2: float):
        """Called by MainWindow once the user has clicked two points on the
        image while this dialog's 'Pick Range on Image' was active."""
        self._loading = True
        self.full_range_check.setChecked(False)
        self.x_from_spin.setValue(min(x1, x2))
        self.x_to_spin.setValue(max(x1, x2))
        self._sync_range_enabled()
        self._loading = False
        self._emit_change()
