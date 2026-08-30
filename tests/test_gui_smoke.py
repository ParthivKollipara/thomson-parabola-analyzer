"""
tests.test_gui_smoke
======================
End-to-end GUI smoke tests. These drive the real MainWindow (no mocking of
core logic) through the full interactive workflow: load -> zero -> proton search ->
fit -> species -> spectrum -> ROI sync -> theme switch -> project
save/load -> crop. They run with the Qt "offscreen" platform plugin so they
work in CI / headless environments without a real display.

Skipped automatically if PySide6 is not installed.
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
def main_window(qapp):
    from gui.main_window import MainWindow
    win = MainWindow()
    yield win
    win.close()


def _write_shot(tmp_path, x0, y0, E_field, direction, name="shot.tif"):
    import tifffile
    from tests.synthetic_data import make_synthetic_shot
    img, gt = make_synthetic_shot(x0=x0, y0=y0, E_field=E_field, trace_direction=direction)
    path = tmp_path / name
    tifffile.imwrite(str(path), img)
    return path, gt


def test_full_workflow_through_gui(main_window, tmp_path):
    path, gt = _write_shot(tmp_path, 80.0, 350.0, 5e5, "RIGHT")

    win = main_window
    win.params_panel.polarity_combo.setCurrentText("normal")
    win.params_panel.zero_xmin.setValue(40)
    win.params_panel.zero_xmax.setValue(140)
    win.params_panel.zero_ymin.setValue(310)
    win.params_panel.zero_ymax.setValue(390)

    win.load_image_path(str(path))
    assert win.session.signal is not None

    win.on_detect_zero()
    assert win.session.zero_point is not None
    assert abs(win.session.zero_point.x - gt["x0"]) < 3

    win.on_search_proton()
    assert win.session.proton_search.direction == "RIGHT"

    win.on_fit()
    assert win.session.fit.success

    win.on_species()
    assert len(win.session.species_scores) > 0

    win.on_spectrum()
    assert len(win.session.spectrum.energy_mev) > 0


def test_roi_signal_updates_parameter_fields(main_window, tmp_path):
    path, gt = _write_shot(tmp_path, 80.0, 350.0, 5e5, "RIGHT")
    win = main_window
    win.load_image_path(str(path))

    win.image_viewer.viewbox.set_mode("zero_roi")
    win.image_viewer.viewbox.set_roi_rect(20, 300, 150, 400)
    win._on_zero_roi_finished(20, 300, 150, 400)

    assert win.params_panel.zero_xmin.value() == 20
    assert win.params_panel.zero_xmax.value() == 150
    assert win.params_panel.zero_ymin.value() == 300
    assert win.params_panel.zero_ymax.value() == 400


def test_theme_switch_does_not_crash(main_window):
    main_window._apply_theme("dark")
    main_window._apply_theme("light")


def test_crop_resets_downstream_state(main_window, tmp_path):
    path, gt = _write_shot(tmp_path, 80.0, 350.0, 5e5, "RIGHT")
    win = main_window
    win.params_panel.polarity_combo.setCurrentText("normal")
    win.params_panel.zero_xmin.setValue(40)
    win.params_panel.zero_xmax.setValue(140)
    win.params_panel.zero_ymin.setValue(310)
    win.params_panel.zero_ymax.setValue(390)
    win.load_image_path(str(path))
    win.on_detect_zero()
    assert win.session.zero_point is not None

    win._apply_crop(10, 10, 700, 650)
    assert win.session.zero_point is None
    assert win.session.signal.shape == (640, 690)


def test_project_save_load_via_gui(main_window, tmp_path):
    path, gt = _write_shot(tmp_path, 80.0, 350.0, 5e5, "RIGHT")
    win = main_window
    win.params_panel.polarity_combo.setCurrentText("normal")
    win.params_panel.zero_xmin.setValue(40)
    win.params_panel.zero_xmax.setValue(140)
    win.params_panel.zero_ymin.setValue(310)
    win.params_panel.zero_ymax.setValue(390)
    win.load_image_path(str(path))
    win.on_detect_zero()
    win.on_search_proton()
    win.on_fit()

    from app_io.project_io import save_project, load_project
    proj_path = tmp_path / "proj.tpaproj"
    save_project(proj_path, win.session.filepath, win.params_panel.get_parameters(),
                 zero_point=win.session.zero_point, ridge=win.session.ridge, fit=win.session.fit)
    doc = load_project(proj_path)
    assert doc["fit"].E_field == win.session.fit.E_field
