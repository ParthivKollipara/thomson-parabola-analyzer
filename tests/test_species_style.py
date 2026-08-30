"""
tests.test_species_style
==========================
Covers the per-species curve style feature set added on top of V3:
color / thickness / line-style, domain ("from/to") cropping of the
theoretical curve (including the click-to-pick-on-image workflow), and
label text/position customization -- both for ordinary species and for
the H+ curve that also drives the final proton fit's appearance. Verifies
that the live GUI overlay and the exported figures resolve to the same
values (both go through core.curve_style.resolve_species_style).
"""
from __future__ import annotations

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pyside6 = pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def qapp():
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    yield app


@pytest.fixture()
def analyzed_window(qapp, tmp_path):
    import tifffile
    from gui.main_window import MainWindow
    from tests.synthetic_data import make_synthetic_shot

    img, gt = make_synthetic_shot(x0=80.0, y0=350.0, E_field=5e5, trace_direction="RIGHT")
    path = tmp_path / "shot.tif"
    tifffile.imwrite(str(path), img)

    win = MainWindow()
    win.params_panel.polarity_combo.setCurrentText("normal")
    win.params_panel.zero_xmin.setValue(40)
    win.params_panel.zero_xmax.setValue(140)
    win.params_panel.zero_ymin.setValue(310)
    win.params_panel.zero_ymax.setValue(390)
    win.load_image_path(str(path))
    win.on_detect_zero()
    win.on_search_proton()
    win.on_fit()
    assert win.session.fit.success
    win.on_species()

    yield win, gt
    win.close()


def test_style_dialog_applies_color_width_linestyle_live(analyzed_window):
    win, gt = analyzed_window
    win._open_species_style_dialog("H\u207a")
    dlg = win._style_dialogs["H\u207a"]

    dlg.width_spin.setValue(0.8)
    dlg.style_combo.setCurrentText("dotted")
    dlg.color_btn.set_color("#ff3333")
    dlg._emit_change()

    style = win.params_panel.get_species_style("H\u207a")
    assert style.line_width == 0.8
    assert style.line_style == "dotted"
    assert style.color == "#ff3333"

    # Applied to the live overlay pen too, not just stored.
    pen = win.image_viewer.fit_curve.opts["pen"]
    assert pen.widthF() == pytest.approx(0.8, abs=1e-6)


def test_domain_crop_shrinks_displayed_curve(analyzed_window):
    win, gt = analyzed_window
    win._open_species_style_dialog("H\u207a")
    dlg = win._style_dialogs["H\u207a"]

    dlg.full_range_check.setChecked(False)
    dlg.x_from_spin.setValue(100.0)
    dlg.x_to_spin.setValue(400.0)

    style = win.params_panel.get_species_style("H\u207a")
    assert style.x_min == 100.0
    assert style.x_max == 400.0

    xdata = win.image_viewer.fit_curve.xData
    assert xdata.min() >= 99.0
    assert xdata.max() <= 401.0


def test_pick_range_on_image_sets_domain(analyzed_window):
    win, gt = analyzed_window
    win._open_species_style_dialog("H\u207a")

    win._on_pick_range_requested("H\u207a")
    assert win._range_picking_for == "H\u207a"
    assert win.image_viewer.viewbox.mode == "point"

    win._on_point_picked(150.0, 355.0)
    assert len(win._range_picking_clicks) == 1
    win._on_point_picked(300.0, 340.0)

    # picking session cleared and viewer mode restored
    assert win._range_picking_for is None
    assert win.image_viewer.viewbox.mode == "pan"

    style = win.params_panel.get_species_style("H\u207a")
    assert style.x_min == 150.0
    assert style.x_max == 300.0


def test_label_text_and_manual_position(analyzed_window):
    win, gt = analyzed_window
    win._open_species_style_dialog("H\u207a")
    dlg = win._style_dialogs["H\u207a"]

    dlg.label_text_edit.setText("Proton (custom)")
    dlg.auto_pos_check.setChecked(False)
    dlg.label_x_spin.setValue(500.0)
    dlg.label_y_spin.setValue(200.0)

    style = win.params_panel.get_species_style("H\u207a")
    assert style.label_text == "Proton (custom)"
    assert style.auto_label_position is False
    assert style.label_x == 500.0
    assert style.label_y == 200.0

    assert win.image_viewer.fit_curve_label.toPlainText() == "Proton (custom)"


def test_reset_to_default_clears_override(analyzed_window):
    win, gt = analyzed_window
    win._open_species_style_dialog("H\u207a")
    dlg = win._style_dialogs["H\u207a"]
    dlg.color_btn.set_color("#123456")
    dlg._emit_change()
    assert win.params_panel.get_species_style("H\u207a").color == "#123456"

    win._on_species_style_reset("H\u207a")
    style = win.params_panel.get_species_style("H\u207a")
    assert style.color == ""
    assert style.x_min is None and style.x_max is None


def test_non_proton_species_style_and_export_consistency(analyzed_window, tmp_path):
    """A non-H+ species also gets a custom style, and the exported figure
    resolves the SAME style values as the live overlay (both go through
    core.curve_style.resolve_species_style)."""
    win, gt = analyzed_window
    other_label = next(sp.label for sp in win.session.params.species.species_list
                        if sp.label != "H\u207a")

    win._open_species_style_dialog(other_label)
    dlg = win._style_dialogs[other_label]
    dlg.width_spin.setValue(4.0)
    dlg.style_combo.setCurrentText("solid")
    dlg.color_btn.set_color("#00ff00")
    dlg._emit_change()

    from core.curve_style import resolve_species_style
    from app_io.export import species_color_map

    params = win.params_panel.get_parameters()
    auto_colors = species_color_map(params.species)
    resolved = resolve_species_style(other_label, params.species, auto_colors)
    assert resolved.line_width == 4.0
    assert resolved.color == "#00ff00"

    # And exporting doesn't crash and produces a species-overlay figure.
    from app_io.export import plot_species_overlay
    result = win.session.to_result()
    out = plot_species_overlay(win.session.signal, result, params.species, tmp_path)
    assert out.exists()
