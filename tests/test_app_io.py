import numpy as np
import tifffile

from app_io.csv_io import save_all_csv, save_combined_batch_csv
from app_io.export import export_all_figures
from app_io.project_io import save_project, load_project
from core.models import default_parameters, ZeroPointSettings, RidgeSettings
from core.pipeline import analyze_image
from tests.synthetic_data import make_synthetic_shot


def _make_result(tmp_path, name="shot.tif", x0=80.0, y0=350.0, E_field=5e5):
    img, gt = make_synthetic_shot(x0=x0, y0=y0, E_field=E_field, trace_direction="RIGHT")
    tif_path = tmp_path / name
    tifffile.imwrite(str(tif_path), img)

    params = default_parameters()
    params.polarity_mode = "normal"
    params.zero_point = ZeroPointSettings(use_manual_roi=True, x_min=int(x0) - 40,
                                           x_max=int(x0) + 60, y_min=int(y0) - 40,
                                           y_max=int(y0) + 40)
    params.ridge = RidgeSettings()
    result = analyze_image(tif_path, params)
    return result, params, img


def test_csv_export_creates_files(tmp_path):
    result, params, img = _make_result(tmp_path)
    outdir = tmp_path / "out"
    outdir.mkdir()
    paths = save_all_csv(result, outdir)
    for p in paths.values():
        assert p.exists()
        assert p.stat().st_size > 0


def test_combined_batch_csv(tmp_path):
    result1, params, img1 = _make_result(tmp_path, name="a.tif")
    result2, _, _ = _make_result(tmp_path, name="b.tif")
    outdir = tmp_path / "out"
    outdir.mkdir()
    combined = save_combined_batch_csv([result1, result2], outdir)
    assert combined.exists()
    text = combined.read_text()
    assert "a.tif" in text and "b.tif" in text


def test_figure_export_png(tmp_path):
    result, params, img = _make_result(tmp_path)
    outdir = tmp_path / "figs"
    outdir.mkdir()
    figs = export_all_figures(img, img, result, params.species, outdir, fmt="png", dpi=100)
    for p in figs.values():
        assert p.exists()
        assert p.stat().st_size > 0


def test_figure_export_svg(tmp_path):
    result, params, img = _make_result(tmp_path)
    outdir = tmp_path / "figs_svg"
    outdir.mkdir()
    figs = export_all_figures(img, img, result, params.species, outdir, fmt="svg", dpi=100)
    for p in figs.values():
        assert p.suffix == ".svg"
        assert p.exists()


def test_project_save_load_roundtrip(tmp_path):
    result, params, img = _make_result(tmp_path)
    proj_path = tmp_path / "shot.tpaproj"
    save_project(proj_path, result.filepath, params, zero_point=result.zero_point,
                 ridge=result.ridge, fit=result.fit, species_scores=result.species_scores,
                 spectrum=result.spectrum)
    assert proj_path.exists()

    loaded = load_project(proj_path)
    assert loaded["source_image"] == result.filepath
    assert loaded["parameters"].geometry.b_field == params.geometry.b_field
    assert abs(loaded["zero_point"].x - result.zero_point.x) < 1e-6
    assert loaded["fit"].E_field == result.fit.E_field
    assert len(loaded["ridge"].x) == len(result.ridge.x)
    assert len(loaded["species_scores"]) == len(result.species_scores)
    assert len(loaded["spectrum"].energy_mev) == len(result.spectrum.energy_mev)


def test_project_save_load_params_only(tmp_path):
    params = default_parameters()
    params.geometry.b_field = 0.77
    proj_path = tmp_path / "params_only.tpaproj"
    save_project(proj_path, None, params)
    loaded = load_project(proj_path)
    assert loaded["source_image"] is None
    assert loaded["parameters"].geometry.b_field == 0.77
    assert loaded["zero_point"] is None
