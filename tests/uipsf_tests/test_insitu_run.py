"""In situ in the PSF calibration window: movies to a saved calibration (M5, step 6)."""
from dataclasses import replace

import numpy as np
import pytest
import tifffile
import torch
from smappy.calibrate.insitu import InSituSettings
from smappy.calibrate.insitu_run import InSituModelSettings, block_order, insitu_spline, movie_rois
from smappy.calibrate.pupil import BeadSettings, OpticsSettings, PSFModelSettings
from smappy.metadata import CameraMetadata

from test_insitu_rois import FOCUS, OPTICS, model_and_shared

f64 = torch.float64
CAMERA = CameraMetadata(conversion=2.0, offset=100.0, pixelsize_um=(0.127, 0.116), read_noise_e=1.6)
OPTICS_SETTINGS = OpticsSettings(NA=1.43, wavelength_nm=680.0, n_immersion=1.516, n_medium=1.335, pixel_x_nm=127.0,
                                 pixel_y_nm=116.0)


@pytest.fixture(scope="module")
def movie_file(tmp_path_factory):
    """100 molecules 0–1400 nm deep, a quarter on the coverslip, 150 frames of 64 × 64, as a uint16 TIFF."""
    from smappy.simulate import BlinkingSettings

    from uipsf.movie import MovieSettings, simulate_movie
    model, shared = model_and_shared(P=24)
    s = MovieSettings(size_px=(64, 64), n_frames=150, fluorophores=100, heights_nm=(0.0, 1400.0), on_coverslip=0.25,
                      illumination_fwhm_px=100.0, seed=1,
                      blinking=BlinkingSettings(photons=6000.0, photons_std=3000.0, on_time=1.5, blinks=3.0))
    movie = simulate_movie(model, shared, s)
    folder = tmp_path_factory.mktemp("insitu") / "cells_M2"
    folder.mkdir()
    path = folder / "movie.tif"
    tifffile.imwrite(path, np.round(movie.frames / CAMERA.adu_to_photons + CAMERA.offset).astype(np.uint16))
    return path, movie


SELECTION = InSituSettings(block_frames=150, molecules=63)          # 3 a bin


def small_model(optics, spec, roi_shape, focus_nm, z_max_nm=2000.0, device=None, dtype=torch.float32, held=None,
                fit_focus=True, fit_tilt=False, field_centre_px=None):
    """`insitu_model` with a pupil of 16 samples on the CPU instead of 64, for seconds rather than a minute: the
    same builder (`uipsf.model.build`), a smaller grid."""
    from dataclasses import replace

    import uipsf
    from uipsf.model import make_psf, pupil_grid
    spec = replace(spec, saf_damping=False)
    grid = pupil_grid(optics, spec, size=16, device="cpu", dtype=dtype)
    psf = make_psf(optics, spec, roi_shape, held=held, grid=grid)
    geometry = uipsf.model.InSituGeometry(focus_nm, fit_focus=fit_focus, fit_tilt=fit_tilt)
    from uipsf.workflows.calibrate import field_for
    field = None if field_centre_px is None else field_for(psf, field_centre_px, optics.pixel_size_nm)
    return uipsf.ForwardModel([uipsf.model.Channel(psf, field=field)], geometry=geometry,
                              intensity=uipsf.model.Bleaching(order=0))


def small(**kw):
    """The PSF model of these small runs: the movie's own blur, no pixel blur under it (it was drawn without)."""
    return BeadSettings(psf=PSFModelSettings(**{"zernike_order": 2, "blur_nm": 30.0, "pixel_blur": False, **kw}))


def test_blocks_are_read_coarse_to_fine_over_the_whole_movie_and_a_short_one_whole():
    assert block_order(150, 200) == [0]
    starts = block_order(10000, 200)
    assert sorted(starts) == list(range(0, 10000, 200))               # every block, once
    # wherever reading stops, it has been spread over the movie: the first ten span it
    assert starts[:2] == [0, 5000] and max(starts[:10]) - min(starts[:10]) > 8000


def test_molecules_are_found_in_a_movie_through_the_camera(movie_file):
    path, movie = movie_file
    rois = movie_rois([path], SELECTION, CAMERA)
    used = rois.ids("used")
    assert len(used) > 25 and rois.sources[0]["read"] == [0]
    # every unit is in the movie's own frames and on a molecule on in that frame
    t, (px, py) = movie.truth, OPTICS.pixel_size_nm
    near = []
    for i in used:
        on = t.frame == rois.units.frames[i][0]
        near.append(np.hypot(t.x_nm[on] / px - rois.units.x_px[i], t.y_nm[on] / py - rois.units.y_px[i]).min() < 3)
    assert np.mean(near) > 0.9 and rois.read_noise_var == pytest.approx(CAMERA.readout_variance)


def test_the_in_situ_geometry_survives_the_model_file(tmp_path):
    import uipsf
    from uipsf.export import build, describe
    model, _ = model_and_shared()
    again = build(describe(model), device="cpu", dtype=f64)
    assert isinstance(again.geometry, uipsf.model.InSituGeometry)
    assert (again.geometry.focus_nm, again.geometry.focus_prior_nm) == (600.0, 500.0)


def test_a_sampled_height_is_the_models_psf_at_that_depth():
    from uipsf.export import sample_heights
    model, shared = model_and_shared()
    h = torch.tensor([0.0, 400.0, 900.0], dtype=f64)
    sampled = sample_heights(model, shared, h, 15)
    pos = torch.zeros(3, 1, 3, dtype=f64)
    pos[..., 2] = -FOCUS
    direct = model.psf(shared, pos, h[:, None])[:, 0]
    assert torch.allclose(sampled.double(), direct, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("z", ["focus", "height"])
def test_the_spline_z_is_the_height_above_focus_or_above_the_coverslip(z):
    model, shared = model_and_shared()
    cal = insitu_spline(model, shared, (100.0, 1300.0), 20.0, 15, z)
    sharpest = cal.parameters["in_focus_height_nm"]
    assert 0 <= cal.z0 <= cal.coeff.shape[1]
    planes = np.arange(cal.psf.shape[0])
    heights = cal.parameters["sampling"]["heights_nm"][1] - planes * 20.0
    reference = 0.0 if z == "height" else sharpest
    assert np.allclose(cal.z_index_to_nm(planes), heights - reference)
    if z == "height":
        assert heights.min() <= 0.0                          # reaches the coverslip, where z0 is
    assert np.isclose(cal.psf.sum(axis=(1, 2)).max(), 1.0)


def test_without_a_start_model_the_astigmatism_typed_in_starts_the_pupil():
    import math

    from smappy.calibrate.insitu_run import start_shared
    model, _ = model_and_shared()
    start, previous = start_shared(model, "", 54.1, 680.0)
    phase = start["pupil.phase"]
    assert previous is None and float(phase[model.psf.pupil.phase_modes.index(6)]) == pytest.approx(
        2 * math.pi * 54.1 / 680.0)
    assert float(phase.abs().sum()) == pytest.approx(float(phase.abs().max()))


@pytest.mark.slow
def test_a_movie_becomes_a_saved_in_situ_calibration(movie_file, tmp_path, monkeypatch):
    # The plumbing, on a small model: a TIFF through the camera, one round, saved and read back.  How well the
    # rounds learn is test_insitu_rounds', the window's full-size model the benchmark's
    # (benchmarks/uipsf/synthetic/insitu_movie.py).
    from smappy.calibrate.insitu_run import run_insitu
    from smappy.calibrate.pupil import carries_model

    import uipsf
    import uipsf.workflows
    import uipsf.workflows.insitu as insitu_module
    monkeypatch.setattr(uipsf.workflows, "insitu_model", small_model)
    monkeypatch.setattr(insitu_module, "HEIGHT_STEP_NM", 300.0)          # 7 starting heights, not 13
    path, _ = movie_file
    result = run_insitu([path], OPTICS_SETTINGS, small(),
                        InSituModelSettings(focus_nm=500.0, astigmatism_nm=0.4 * 680 / (2 * np.pi), max_rounds=1),
                        SELECTION, camera=CAMERA, save_to=tmp_path / "insitu_3dcal.h5")
    assert result.saved.exists() and carries_model(result.saved)
    assert result.calibration.parameters["method"] == "uipsf2_insitu"
    learned = uipsf.load_model(result.saved, device="cpu")
    assert learned.model.geometry.focus_nm == pytest.approx(result.model.geometry.focus_nm)
    assert float(learned.shared["geometry.focus"]) == pytest.approx(float(result.cal.shared()["geometry.focus"]))


@pytest.mark.slow
def test_field_dependence_in_situ_draws_over_the_field_reports_it_and_saves_node_splines(movie_file, tmp_path,
                                                                                         monkeypatch):
    """*field dependence* through a whole in situ run, on a small model: the molecules redrawn evenly over the
    field, the field learnt (the movie has none, so it is reported not significant), the coverslip's edge
    measured over the field, and the spline saved -- one spline, since 8 µm tell no field."""
    from smappy.calibrate.insitu_run import run_insitu
    from smappy.calibrate.psf_methods import _field_text

    import uipsf.workflows
    import uipsf.workflows.insitu as insitu_module
    monkeypatch.setattr(uipsf.workflows, "insitu_model", small_model)
    monkeypatch.setattr(insitu_module, "HEIGHT_STEP_NM", 300.0)
    path, _ = movie_file
    result = run_insitu([path], OPTICS_SETTINGS, replace(small(zernike_order=3), field_dependence=True),
                        InSituModelSettings(focus_nm=500.0, astigmatism_nm=0.4 * 680 / (2 * np.pi), max_rounds=1),
                        SELECTION, camera=CAMERA, save_to=tmp_path / "insitu_3dcal.h5")
    field = result.cal.model.channels[0].field
    assert field is not None and [j for j, _ in field.terms] == [5, 6, 7, 8]
    assert result.rois.state.count("used") > 0
    # the movie's 64 px (8 µm) are no field: what the polynomial takes up there is the small model's misfit,
    # which varies over the movie's Gaussian illumination with the brightness -- 31 nats against a threshold of
    # 27 -- so a field this small is not judged (`diagnostics.field.MIN_SPAN_UM`)
    text = _field_text(result.cal, result.calibration)
    assert "cannot be told over only" in text and "molecules" in text
    # 63 molecules are too few to measure the coverslip's edge in regions (`edge_over_field`): no line about it
    assert not any("coverslip's edge over the field" in m for m in result.messages)
    # and so the spline is one, not a grid of that misfit
    assert result.calibration.field_splines is None
    import uipsf
    learned = uipsf.load_model(result.saved, device="cpu")
    assert learned.model.channels[0].field is not None


def test_an_in_situ_spline_of_a_field_dependent_model_has_node_splines_over_the_molecules():
    from smappy.calibrate.insitu_run import insitu_spline

    import uipsf
    from uipsf.model import Channel
    from uipsf.workflows.calibrate import field_for
    model, shared = model_and_shared()
    psf = model.channels[0].psf
    fielded = uipsf.ForwardModel([Channel(psf, field=field_for(psf, (500.0, 500.0), psf.grid.optics.pixel_size_nm))],
                                 geometry=model.geometry, intensity=model.intensity)
    field = fielded.channels[0].field
    shared = dict(shared, **{"field.phase": torch.tensor([0.5 if t == (6, 1, 0) else 0.0 for t in field.layout],
                                                         dtype=f64)})
    cal = insitu_spline(fielded, shared, (100.0, 1300.0), 50.0, 15, extent=((0.0, 0.0), (1000.0, 1000.0)))
    assert cal.field_splines is not None and cal.field_splines.shape[0] >= 3
    assert cal.parameters["field_grid"] == list(cal.field_splines.shape)
    assert cal.field_splines.coeff.shape[1:] == cal.coeff.shape
    plain = insitu_spline(model, {k: v for k, v in shared.items() if k != "field.phase"}, (100.0, 1300.0), 50.0, 15)
    assert np.allclose(plain.coeff, cal.coeff, atol=1e-6)      # the centre is the field's centre


@pytest.mark.slow
def test_learn_coverslip_tilt_learns_it_in_situ_and_keeps_it_in_the_files(movie_file, tmp_path, monkeypatch):
    # *learn coverslip tilt* through to the model, its result and both files.  The movie has no tilt, but its
    # pupil a coma (Noll 7, -0.2 rad) that order 2 cannot hold, so the tilt along y takes it: no value is
    # asserted.  Whether a tilt is found is test_tilt's (the model) and test_coverslip_calibration's (the
    # window, beads).
    from smappy.calibrate.insitu_run import run_insitu

    import uipsf
    import uipsf.workflows
    import uipsf.workflows.insitu as insitu_module
    from uipsf.diagnostics import coverslip_tilt
    monkeypatch.setattr(uipsf.workflows, "insitu_model", small_model)
    monkeypatch.setattr(insitu_module, "HEIGHT_STEP_NM", 300.0)
    path, _ = movie_file
    result = run_insitu([path], OPTICS_SETTINGS, replace(small(), fit_tilt=True),
                        InSituModelSettings(focus_nm=500.0, astigmatism_nm=0.4 * 680 / (2 * np.pi), max_rounds=1),
                        SELECTION, camera=CAMERA, save_to=tmp_path / "tilt_3dcal.h5")
    assert result.model.geometry.fit_tilt
    degrees, crlb = coverslip_tilt(result.cal)
    assert np.all(np.isfinite(crlb)) and np.all(crlb > 0), (degrees, crlb)
    assert np.allclose([v for v, _ in result.calibration.parameters["coverslip_tilt_deg"]], degrees)
    learned = uipsf.load_model(result.saved, device="cpu")
    assert np.allclose(np.degrees(learned.shared["geometry.tilt"].numpy()), degrees, atol=1e-6)


@pytest.mark.slow
def test_the_focus_from_the_data_moves_a_guess_toward_the_truth_before_any_learning(movie_file, monkeypatch):
    import uipsf.workflows.insitu_rounds as rounds
    from uipsf.noise import ShiftedPoisson
    from uipsf.workflows.insitu_rounds import focus_from_data
    monkeypatch.setattr(rounds, "FOCUS_SEARCH_STEP_NM", 500.0)          # 7 starting heights over 0–3 µm
    path, _ = movie_file
    rois = movie_rois([path], SELECTION, CAMERA)
    o = OPTICS_SETTINGS.optics(CAMERA, 1)[0]
    roi = rois.units.regions.shape[-1]
    model = small_model(o, small(zernike_order=3, magnitude="fixed").psf, (roi, roi), 1000.0)
    phase = torch.zeros(len(model.psf.pupil.phase_modes))
    phase[model.psf.pupil.phase_modes.index(6)] = 0.4
    focus, edge = focus_from_data(model, rois, {"pupil.phase": phase}, ShiftedPoisson(), 1000.0, molecules=30)
    assert abs(focus - FOCUS) < abs(1000.0 - FOCUS) / 2 and np.isfinite(edge.sd_nm)


def test_the_window_offers_in_situ_with_its_own_section_and_finds_molecules_in_a_movie(movie_file, monkeypatch):
    pytest.importorskip("PySide6")
    import time

    import smappy.calibrate.insitu_run as run_module
    from smappy.calibrate.psf_window import PSFCalibrationWindow
    from smappy.gui import make_app
    app = make_app()
    path, _ = movie_file
    original = run_module.movie_rois
    monkeypatch.setattr(run_module, "movie_rois", lambda paths, s, camera=None, progress=None:
                        original(paths, s, CAMERA, progress))
    window = PSFCalibrationWindow([path])
    window.sample_box.setCurrentText("blinking molecules in the sample (in situ)")
    shown = {k: v.isVisibleTo(window) for k, v in window.sections.items()}
    assert shown["in situ"] and not shown["beads"] and window.detect_button.text() == "Detect molecules"
    assert window.files_section.button.text() == "movies" and window.mode_box.currentText() == "Single channel"
    form = window.model_form                                  # *field dependence*, offered in situ and read
    assert form.row_layouts["field_dependence"].isRowVisible(form.fields["field_dependence"])
    form.set_values(dict(field_dependence=True))
    assert window._part("model").field_dependence
    form.set_values(dict(field_dependence=False))
    window.optics_form.set_values(dict(NA=1.43, wavelength_nm=680.0, n_immersion=1.516))
    window.medium_form.set_values(dict(medium="typed", n_medium=1.335))
    window.insitu_detection_form.set_values(dict(molecules=63))
    window.detect()
    start = time.time()
    while window.busy and time.time() - start < 60:
        app.processEvents()
        time.sleep(0.02)
    states = [window.bead_table.item(r, 0).text() for r in range(window.bead_table.rowCount())]
    assert states[0] == "used" and any(s.startswith("rejected") for s in states)
    assert window.stack_browser.movie and window.stack_browser.positions
    window.close()


def test_a_pupil_kept_from_a_model_starts_in_situ_where_that_model_ended():
    # every Zernike, phase in nm so that it holds at another wavelength; the astigmatism typed wins
    import math
    from types import SimpleNamespace

    from smappy.calibrate.insitu_run import start_shared
    from smappy.calibrate.pupil import objective_pupil
    model, shared = model_and_shared()
    kept = objective_pupil(SimpleNamespace(model=model, shared=lambda: shared), source="beads_3dcal.h5")
    modes = model.psf.pupil.phase_modes
    assert kept["phase_nm"]["6"] == pytest.approx(0.7 * 680 / (2 * math.pi), abs=1e-3)
    assert set(kept["phase_nm"]) == {str(j) for j in modes} and kept["source"] == "beads_3dcal.h5"
    start, previous = start_shared(model, "", 0.0, 680.0, kept)
    assert previous is None and torch.allclose(start["pupil.phase"], shared["pupil.phase"], atol=1e-4)
    # at another emission the same wavefront is other radians
    longer, _ = start_shared(model, "", 0.0, 2 * 680.0, kept)
    assert torch.allclose(longer["pupil.phase"], shared["pupil.phase"] / 2, atol=1e-4)
    typed, _ = start_shared(model, "", 40.0, 680.0, kept)
    assert float(typed["pupil.phase"][modes.index(6)]) == pytest.approx(2 * math.pi * 40 / 680)


KEPT = {"kind": "zernike", "phase_nm": {"5": 3.0, "6": 60.0, "11": 20.0, "12": -4.0, "22": 3.0, "37": 2.0},
        "magnitude": {"2": 0.01, "4": -0.1, "6": 0.02, "11": -0.07, "22": -0.05}, "wavelength_nm": 676.0}
#: a minimal bead model's description, as `VectorPSF.describe` gives it and the microscope keeps it
KEPT_MINIMAL = {"kind": "minimal", "phase_nm": {"5": 3.0, "6": 60.0, "11": 20.0, "37": 2.0}, "gamma": 0.37,
                "sigma_nm": [25.0, 25.0], "pixel_blur": True, "wavelength_nm": 676.0}


def test_in_situ_holds_the_kept_pupils_symmetric_magnitude_and_its_phase_above_the_order():
    import math

    from smappy.calibrate.insitu_run import held_pupil
    held = held_pupil(None, KEPT, 6, 580.0)
    assert held.magnitude == {4: -0.1, 11: -0.07, 22: -0.05} and held.gamma is None    # m = 0 only: not 2 or 6
    assert set(held.phase) == {37}                                       # Noll 37 is order 8, 22 order 6
    assert held.phase[37] == pytest.approx(2 * math.pi * 2.0 / 580.0)    # nm of wavefront, at this emission
    assert "microscope" in held.source and held.kind == "fixed"
    assert not held_pupil(None, None, 6, 580.0) and held_pupil(None, None, 6, 580.0).source == ""


def test_in_situ_holds_a_minimal_models_gamma_and_its_phase_above_the_order():
    from smappy.calibrate.insitu_run import held_pupil
    held = held_pupil(None, KEPT_MINIMAL, 6, 580.0)
    assert held.gamma == 0.37 and not held.magnitude and set(held.phase) == {37} and held.kind == "minimal"
    o = OPTICS_SETTINGS.optics(CAMERA, 1)[0]
    model = small_model(o, small(magnitude=held.kind).psf, (15, 15), 600.0, held=held)
    pupil = model.psf.pupil
    names = {s.name for s in model.psf.specs()}
    assert pupil.held_gamma == 0.37 and "pupil.gamma" not in names and 37 in pupil.held_phase
    assert not pupil.ring                                                # in situ never learns SAF damping


def test_in_situ_holding_a_bead_models_gamma_holds_its_learnt_na_too():
    """A bead model learnt with *learn NA* hands its NA over with γ: in situ cuts there and learns neither,
    *learn NA* ticked or not; without a learnt NA in the description, in situ learns it when ticked."""
    from smappy.calibrate.insitu_run import held_pupil
    held = held_pupil(None, KEPT_MINIMAL | {"na": 1.38}, 6, 580.0)
    assert held.na == 1.38 and held.gamma == 0.37
    o = OPTICS_SETTINGS.optics(CAMERA, 1)[0]
    for learn in (False, True):
        model = small_model(o, small(magnitude=held.kind, learn_na=learn).psf, (15, 15), 600.0, held=held)
        names = {s.name for s in model.psf.specs()}
        assert model.psf.pupil.na == pytest.approx(1.38) and not model.psf.pupil.learn_na
        assert not names & {"pupil.na", "pupil.gamma"}
    free = small_model(o, small(learn_na=True).psf, (15, 15), 600.0)
    assert "pupil.na" in {s.name for s in free.psf.specs()}


def test_a_start_model_s_pupil_is_held_whole_its_own_held_modes_included():
    from types import SimpleNamespace

    from smappy.calibrate.insitu_run import held_pupil

    import uipsf
    grid = uipsf.PupilGrid.build(OPTICS, 16, device="cpu", dtype=f64)
    pupil = uipsf.ZernikePupil(grid, n_max=4, held_phase={22: 0.03}, held_magnitude={11: -0.07})
    shared = {"pupil.phase": torch.zeros(len(pupil.phase_modes), dtype=f64),
              "pupil.magnitude": torch.full((len(pupil.magnitude_modes),), 0.01, dtype=f64)}
    previous = SimpleNamespace(model=uipsf.ForwardModel(uipsf.VectorPSF(grid, pupil, (9, 9))), shared=shared)
    held = held_pupil(previous, KEPT, 4, OPTICS.wavelength_nm)
    assert held.phase == pytest.approx({22: 0.03}, abs=1e-4)              # kept to 0.001 nm
    assert held.magnitude == pytest.approx({4: 0.01, 11: -0.07}) and held.source == "the start model"


@pytest.mark.slow
@pytest.mark.parametrize("learn", ["phase", "apodisation"])
def test_in_situ_holds_the_start_or_learns_gamma_with_the_focus_pinned(movie_file, monkeypatch, learn):
    # the microscope's kept pupil (`microscope_db.pupil_of`), one round on the small model, nothing saved
    import smappy.microscope_db as db
    from smappy.calibrate.insitu_run import run_insitu
    from smappy.calibrate.pupil import RunSettings

    import uipsf.model
    import uipsf.workflows
    import uipsf.workflows.insitu as insitu_module
    monkeypatch.setattr(uipsf.workflows, "insitu_model", small_model)
    monkeypatch.setattr(insitu_module, "HEIGHT_STEP_NM", 300.0)
    monkeypatch.setattr(db, "pupil_of", lambda scope: KEPT)
    path, _ = movie_file
    result = run_insitu([path], OPTICS_SETTINGS, small(),
                        InSituModelSettings(focus_nm=500.0, astigmatism_nm=0.4 * 680 / (2 * np.pi), max_rounds=1,
                                            learn=learn), SELECTION, camera=CAMERA,
                        run=RunSettings(save_model=False))
    pupil = result.model.psf.pupil
    assert pupil.magnitude_modes == []                                  # m != 0 never learnt in situ
    if learn == "phase":
        assert pupil.held_magnitude == {4: -0.1, 11: -0.07, 22: -0.05} and 22 in pupil.held_phase
        assert result.model.geometry.fit_focus and "held from" in result.messages[0]
    else:
        # nothing held: the minimal magnitude, its γ learnt, and the focus pinned
        assert isinstance(pupil, uipsf.model.MinimalPupil) and pupil.held_gamma is None
        assert not result.model.geometry.fit_focus
        assert any("pinned to the coverslip" in m for m in result.messages)


@pytest.mark.slow
def test_in_situ_from_a_minimal_bead_model_holds_its_gamma(movie_file, monkeypatch):
    # decision 3 (November 2026): in situ holds γ and the phase above the order, learns σ, the focus and the
    # phase up to it, never the SAF damping
    import smappy.microscope_db as db
    from smappy.calibrate.insitu_run import run_insitu
    from smappy.calibrate.pupil import RunSettings

    import uipsf.model
    import uipsf.workflows
    import uipsf.workflows.insitu as insitu_module
    monkeypatch.setattr(uipsf.workflows, "insitu_model", small_model)
    monkeypatch.setattr(insitu_module, "HEIGHT_STEP_NM", 300.0)
    monkeypatch.setattr(db, "pupil_of", lambda scope: KEPT_MINIMAL)
    path, _ = movie_file
    result = run_insitu([path], OPTICS_SETTINGS, small(),
                        InSituModelSettings(focus_nm=500.0, astigmatism_nm=0.4 * 680 / (2 * np.pi), max_rounds=1),
                        SELECTION, camera=CAMERA, run=RunSettings(save_model=False))
    pupil = result.model.psf.pupil
    assert isinstance(pupil, uipsf.model.MinimalPupil) and pupil.held_gamma == 0.37 and not pupil.ring
    shared = result.cal.shared()
    assert "pupil.gamma" not in shared and "pupil.ring_h" not in shared and "psf.sigma" in shared
    assert result.model.geometry.fit_focus and "γ = 0.370" in result.messages[0]


@pytest.mark.slow
def test_without_a_bead_model_in_situ_holds_the_microscope_s_gamma_else_a_nominal_one_with_a_warning(
        movie_file, monkeypatch):
    # γ is the objective's: without a start model the microscope's entry gives it, and with nothing there a
    # nominal one is held, with a warning, rather than learnt (where it traded with the focus)
    import smappy.microscope_db as db
    from smappy.calibrate.insitu_run import run_insitu
    from smappy.calibrate.pupil import RunSettings

    import uipsf.model
    import uipsf.workflows
    import uipsf.workflows.insitu as insitu_module
    from uipsf.model.build import NOMINAL_GAMMA
    monkeypatch.setattr(uipsf.workflows, "insitu_model", small_model)
    monkeypatch.setattr(insitu_module, "HEIGHT_STEP_NM", 300.0)
    monkeypatch.setattr(db, "pupil_of", lambda scope: None)
    path, _ = movie_file
    result = run_insitu([path], OPTICS_SETTINGS, small(),
                        InSituModelSettings(focus_nm=500.0, astigmatism_nm=0.4 * 680 / (2 * np.pi), max_rounds=1),
                        SELECTION, camera=CAMERA, run=RunSettings(save_model=False))
    pupil = result.model.psf.pupil
    assert isinstance(pupil, uipsf.model.MinimalPupil) and pupil.held_gamma == NOMINAL_GAMMA
    assert not pupil.ring and pupil.held_phase == {}
    assert result.model.geometry.fit_focus and "nominal" in result.messages[0]
    assert any(m.startswith("warning: the microscope gives no γ") for m in result.messages)
    # the microscope's γ, when its entry has one: no warning
    monkeypatch.setattr(db, "gamma_of", lambda scope, wavelength: (0.2, 1.41, "M9's entry"))
    result = run_insitu([path], OPTICS_SETTINGS, small(),
                        InSituModelSettings(focus_nm=500.0, astigmatism_nm=0.4 * 680 / (2 * np.pi), max_rounds=1),
                        SELECTION, camera=CAMERA, run=RunSettings(save_model=False))
    pupil = result.model.psf.pupil
    assert pupil.held_gamma == 0.2 and pupil.na == pytest.approx(1.41) and "M9's entry" in result.messages[0]
    assert not any(m.startswith("warning") for m in result.messages)


@pytest.mark.slow
def test_in_situ_holding_every_aberration_learns_only_the_focus_and_finds_it(movie_file, monkeypatch):
    # the movie's own pupil kept with the microscope, every mode of it held: nothing of the pupil is learnt, no
    # twin test, and the focus comes from the molecules
    import math

    import smappy.microscope_db as db
    from smappy.calibrate.insitu_run import run_insitu
    from smappy.calibrate.pupil import RunSettings

    import uipsf.workflows
    import uipsf.workflows.insitu as insitu_module
    from test_insitu_rois import FOCUS
    monkeypatch.setattr(uipsf.workflows, "insitu_model", small_model)
    monkeypatch.setattr(insitu_module, "HEIGHT_STEP_NM", 300.0)
    model, shared = model_and_shared()
    wavelength = OPTICS_SETTINGS.optics(CAMERA, 1)[0].wavelength_nm
    kept = {"kind": "zernike", "phase_nm": {str(j): float(v) * wavelength / (2 * math.pi)
                         for j, v in zip(model.psf.pupil.phase_modes, shared["pupil.phase"], strict=True)}}
    monkeypatch.setattr(db, "pupil_of", lambda scope: kept)
    path, _ = movie_file
    result = run_insitu([path], OPTICS_SETTINGS, small(),
                        InSituModelSettings(focus_nm=450.0, max_rounds=3, learn="blur"), SELECTION, camera=CAMERA,
                        run=RunSettings(save_model=False))
    pupil = result.model.psf.pupil
    assert pupil.phase_modes == [] and pupil.magnitude_modes == []
    assert pupil.held_phase[6] == pytest.approx(0.7, rel=1e-6)
    assert result.run.final.twin is None and "every aberration" in result.messages[0]
    # within the small movie's reach: its edge is 27 heights, and a pupil of 16 samples images a movie drawn
    # with 32 (738 nm in 3 rounds alone, up to 820 between threads)
    assert float(result.cal.shared()["geometry.focus"]) == pytest.approx(FOCUS, abs=150)


@pytest.mark.slow
def test_spline_3d_in_situ_learns_the_focus_with_the_beads_aberrations_and_keeps_it(movie_file, tmp_path,
                                                                                      monkeypatch):
    # Spline 3D's *focus* in situ: the movie's own pupil as the bead model, in situ holding all of it,
    # the spline it learnt kept in the configuration directory and fitted with; a second Preview finds it kept
    from dataclasses import replace

    import smappy.calibrate.pupil as pupil_module
    from smappy.calibrate import depth
    from smappy.calibrate.pupil import spline_calibration
    from smappy.io.calibration import save_spline_calibration
    from smappy.plugins import Context
    from smappy.plugins.fit import (
        CameraSettings,
        OutputSettings,
        SourceSettings,
        SplineFit,
        SplineFitSettings,
        SplineModelSettings,
    )

    import uipsf.workflows
    import uipsf.workflows.insitu as insitu_module
    from test_insitu_rois import FOCUS
    from uipsf.export import LearnedPSF, describe
    monkeypatch.setenv("SMAPPY_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(uipsf.workflows, "insitu_model", small_model)
    monkeypatch.setattr(insitu_module, "HEIGHT_STEP_NM", 300.0)
    model, shared = model_and_shared()
    learned = LearnedPSF(model, shared, {}, describe(model), options={"psf": {"zernike_order": 4, "blur_nm": 30.0,
                                                                                    "pixel_blur": False}})
    monkeypatch.setattr(depth, "load", lambda path: learned)
    monkeypatch.setattr(pupil_module, "load_start", lambda path: learned)
    beads = spline_calibration(learned, 20.0, 700.0, 17)
    calibration = tmp_path / "beads_3dcal.h5"
    save_spline_calibration(calibration, replace(beads, parameters=dict(beads.parameters,
                                                                         model_file="beads_3dcal.uipsf.h5")))
    (tmp_path / "beads_3dcal.uipsf.h5").write_bytes(b"")
    path, _ = movie_file
    settings = SplineFitSettings(source=SourceSettings(path=str(path)),
                                 camera=CameraSettings(conversion=2.0, offset=100.0, pixelsize_um=0.127,
                                                       pixelsize_y_um=0.116),
                                 model=SplineModelSettings(source="insitu", calibration=str(calibration), learn="blur"),
                                 output=OutputSettings(save=False))
    plugin = SplineFit()
    # a Preview learns nothing: the start drawn at the edge, its heights shown
    preview = plugin.preview(Context(), settings)
    assert "focus" in preview.plots and not preview.data["error"], preview.data["error"]
    assert depth.found(plugin._focus_key(settings)) is None
    plugin.run(Context(), settings)
    found = depth.found(plugin._focus_key(settings))
    assert found.method == "in situ" and found.focus_nm == pytest.approx(FOCUS, abs=100)
    depth._FOUND.clear()                                               # a new session: the kept file
    result = plugin.run(Context(), settings)
    used = result.settings.model
    assert used.source == "file" and used.focus == "calibrated" and "sample_depth" in used.calibration
    assert used.focus_nm == pytest.approx(found.focus_nm, abs=0.1)
    assert np.quantile(np.asarray(result.locs["z_nm"]), 0.05) > -150    # heights above the coverslip


def test_in_situ_keeps_what_it_learnt_only_where_the_molecules_held_out_agree(monkeypatch):
    # the decision alone: the focus learnt first, the aberrations from the same molecules, the better on the
    # molecules held out kept -- here twice, once each way
    from types import SimpleNamespace

    from smappy.calibrate import depth, insitu_run
    runs = []

    def one(cal, paths, camera, n_med, focus_nm, learn, detection, rounds, progress, cancel, rois=None,
            hold_focus=False, order=None):
        rois = rois or SimpleNamespace(ids=lambda state: np.arange(7))
        out = depth.AutoDepth(650.0 if learn == "blur" else 700.0, 10.0, 0.1, 50, method="in situ")
        out.result = SimpleNamespace(learn=learn, rois=rois)
        runs.append((learn, focus_nm, rois))
        return out
    monkeypatch.setattr(depth, "_insitu", one)
    for better, kept in ((5.0, "phase"), (20.0, "blur")):
        runs.clear()
        monkeypatch.setattr(insitu_run, "heldout_deviance",
                            lambda result, b=better: 10.0 if result.learn == "blur" else b)
        found = depth.insitu_focus(None, ["movie.tif"], CAMERA, learn="phase")
        # the pupil learnt from the focus alone's focus and molecules: both judged on the same ones held out
        assert [r[0] for r in runs] == ["blur", "phase"] and runs[1][1] == 650.0
        assert runs[1][2] is runs[0][2]
        assert found.heldout == {"blur": 10.0, "phase": better}
        if kept == "phase":
            assert found.focus_nm == 700.0 and found.fallback is None
            # (10 - 5) / 2 / 7 nats per molecule
            assert any("explain the 7 molecules held out better than the start's with the focus learnt, by 0.36 "
                       "nats each" in n for n in found.notes)
        else:
            assert found.focus_nm == 650.0 and found.fallback == "phase"
            assert any("no better" in m for m in found.messages)


def test_a_pupil_that_moves_the_focus_beyond_the_guard_is_refused_however_well_it_fits(monkeypatch):
    # M2 August: a better fit of the molecules held out, bought with the focus a micrometre off
    from types import SimpleNamespace

    from smappy.calibrate import depth, insitu_run

    def one(cal, paths, camera, n_med, focus_nm, learn, detection, rounds, progress, cancel, rois=None,
            hold_focus=False, order=None):
        rois = rois or SimpleNamespace(ids=lambda state: np.arange(7))
        out = depth.AutoDepth(692.0 if learn == "blur" else 1718.0, 10.0, 0.1, 50, method="in situ")
        out.result = SimpleNamespace(learn=learn, rois=rois)
        return out
    monkeypatch.setattr(depth, "_insitu", one)
    monkeypatch.setattr(insitu_run, "heldout_deviance", lambda result: 10.0 if result.learn == "blur" else 1.0)
    found = depth.insitu_focus(None, ["movie.tif"], CAMERA, learn="apodisation")
    assert found.focus_nm == 692.0 and found.fallback == "apodisation"
    assert any("+1026 nm" in m and "type the focus" in m for m in found.messages)


def test_a_typed_focus_is_held_while_the_rest_is_learnt(monkeypatch):
    from types import SimpleNamespace

    from smappy.calibrate import depth, insitu_run
    runs = []

    def one(cal, paths, camera, n_med, focus_nm, learn, detection, rounds, progress, cancel, rois=None,
            hold_focus=False, order=None):
        runs.append((learn, focus_nm, hold_focus))
        out = depth.AutoDepth(focus_nm, 10.0, 0.1, 50, method="in situ")
        out.result = SimpleNamespace(learn=learn, rois=rois or SimpleNamespace(ids=lambda state: np.arange(7)))
        return out
    monkeypatch.setattr(depth, "_insitu", one)
    monkeypatch.setattr(insitu_run, "heldout_deviance", lambda result: 10.0 if result.learn == "blur" else 1.0)
    found = depth.insitu_focus(None, ["movie.tif"], CAMERA, focus_nm=450.0, learn="phase", hold_focus=True)
    assert runs == [("blur", 450.0, True), ("phase", 450.0, True)] and found.focus_nm == 450.0
    with pytest.raises(ValueError, match="type it"):
        depth.insitu_focus(None, ["movie.tif"], CAMERA, learn="phase", hold_focus=True)
    # the words before 2026-11-27 still reach the learning
    runs.clear()
    depth.insitu_focus(None, ["movie.tif"], CAMERA, focus_nm=450.0, learn="aberrations")
    assert [r[0] for r in runs] == ["blur", "phase"]


@pytest.mark.long
def test_in_situ_learns_the_astigmatism_a_start_lacks_and_explains_the_held_out_molecules_better(movie_file,
                                                                                                  tmp_path,
                                                                                                  monkeypatch):
    # a start with half the movie's astigmatism: the focus alone cannot make up for it; the aberrations learnt
    # do, which the molecules held out of both runs show
    from smappy.calibrate import depth
    from smappy.calibrate import pupil as pupil_module
    from smappy.calibrate.pupil import spline_calibration

    import uipsf.workflows
    import uipsf.workflows.insitu as insitu_module
    from uipsf.export import LearnedPSF, describe
    monkeypatch.setattr(uipsf.workflows, "insitu_model", small_model)
    monkeypatch.setattr(insitu_module, "HEIGHT_STEP_NM", 300.0)
    model, shared = model_and_shared()
    shared = dict(shared, **{"pupil.phase": shared["pupil.phase"].clone()})
    shared["pupil.phase"][1] *= 0.5
    start = LearnedPSF(model, shared, {}, describe(model),
                       options={"psf": {"zernike_order": 4, "blur_nm": 30.0, "pixel_blur": False}})
    monkeypatch.setattr(depth, "load", lambda path, channels=1: start)
    monkeypatch.setattr(pupil_module, "load_start", lambda path: start)
    cal = spline_calibration(start, 20.0, 700.0, 17)
    cal.source = tmp_path / "beads_3dcal.h5"
    cal.parameters = dict(cal.parameters, model_file="beads_3dcal.uipsf.h5")
    (tmp_path / "beads_3dcal.uipsf.h5").write_bytes(b"")
    path, _ = movie_file
    found = depth.insitu_focus(cal, [path], CAMERA, focus_nm=FOCUS, learn="phase")
    assert found.fallback is None, found.messages
    assert found.heldout["phase"] < found.heldout["blur"]
    assert found.spline.parameters["sample_depth"]["learnt"] == "phase"
    assert found.focus_nm == pytest.approx(FOCUS, abs=150)


def test_spline_3d_asks_before_learning_more_than_the_focus_and_hands_learn_on(monkeypatch, tmp_path):
    # more than the focus asks first (minutes), offering the focus alone; a run hands *learn* to the learning
    # and keys what it keeps by it
    from smappy.calibrate import depth
    from smappy.plugins import Context, PreflightQuestion
    from smappy.plugins.fit import SplineFit, SplineFitSettings, SplineModelSettings
    monkeypatch.setenv("SMAPPY_CONFIG_DIR", str(tmp_path / "config"))
    plugin = SplineFit()
    focus = SplineFitSettings(model=SplineModelSettings(source="insitu", learn="blur"))
    more = SplineFitSettings(model=SplineModelSettings(source="insitu", learn="phase"))
    monkeypatch.setattr(SplineFit, "unknown_camera", lambda self, settings: None)
    assert plugin.preflight(Context(), focus) is None
    asked = plugin.preflight(Context(), more)
    assert isinstance(asked, PreflightQuestion) and "minutes" in asked.text
    assert asked.choices[0].settings.model.learn == "blur"
    assert plugin._focus_key(focus) != plugin._focus_key(more)
    # a focus alone keeps the key it always had: what earlier runs kept is found again
    assert "aberrations" not in plugin._focus_key(focus) and "aberrations" in plugin._focus_key(more)
    monkeypatch.setattr(depth, "found", lambda key: object() if "aberrations" in key else None)
    assert plugin.preflight(Context(), more) is None                       # learnt before: no question


def test_a_pupil_that_puts_the_molecules_under_the_coverslip_is_refused(monkeypatch):
    # M2 Sep from theory: a fifth of the localizations under the coverslip, a focus far from the edge, and
    # still within the depth guard of the focus alone
    from types import SimpleNamespace

    from smappy.calibrate import depth, insitu_run

    def one(cal, paths, camera, n_med, focus_nm, learn, detection, rounds, progress, cancel, rois=None,
            hold_focus=False, order=None):
        rois = rois or SimpleNamespace(ids=lambda state: np.arange(7))
        out = depth.AutoDepth(500.0 if learn == "blur" else 300.0, 10.0, 0.1, 50, method="in situ",
                              below=0.04 if learn == "blur" else 0.22)
        out.result = SimpleNamespace(learn=learn, rois=rois)
        return out
    monkeypatch.setattr(depth, "_insitu", one)
    monkeypatch.setattr(insitu_run, "heldout_deviance", lambda result: 10.0 if result.learn == "blur" else 1.0)
    found = depth.insitu_focus(None, ["movie.tif"], CAMERA, learn="phase")
    assert found.focus_nm == 500.0 and found.fallback == "phase"
    assert any("22 %" in m and "under the coverslip" in m for m in found.messages)


def test_a_theory_start_holds_the_focus_at_the_edge_until_the_phase_is_learnt(monkeypatch):
    from types import SimpleNamespace

    from smappy.calibrate import depth, insitu_run, microscope_psf
    runs = []

    def one(cal, paths, camera, n_med, focus_nm, learn, detection, rounds, progress, cancel, rois=None,
            hold_focus=False, order=None):
        runs.append((learn, focus_nm, hold_focus))
        out = depth.AutoDepth(focus_nm if hold_focus else 163.0, 10.0, 0.1, 50, method="in situ", below=0.03)
        out.result = SimpleNamespace(learn=learn, rois=rois or SimpleNamespace(ids=lambda state: np.arange(7)))
        return out
    monkeypatch.setattr(depth, "_insitu", one)
    monkeypatch.setattr(insitu_run, "heldout_deviance", lambda result: 10.0 if result.learn == "blur" else 1.0)
    monkeypatch.setattr(microscope_psf, "is_theory", lambda cal: True)
    depth.insitu_focus("theory", ["movie.tif"], CAMERA, focus_nm=590.0, learn="phase")
    # the first stage holds the edge's focus; the phase starts there and learns the focus
    assert runs == [("blur", 590.0, True), ("phase", 590.0, False)]
    runs.clear()
    found = depth.insitu_focus("theory", ["movie.tif"], CAMERA, focus_nm=590.0, learn="blur")
    assert runs == [("blur", 590.0, True)] and any("held at the edge" in n for n in found.notes)
    # a bead start learns the focus in the first stage, as before
    monkeypatch.setattr(microscope_psf, "is_theory", lambda cal: False)
    runs.clear()
    depth.insitu_focus("beads", ["movie.tif"], CAMERA, focus_nm=590.0, learn="phase")
    assert runs == [("blur", 590.0, False), ("phase", 163.0, False)]


@pytest.mark.parametrize("asked", [None, 4])
def test_in_situ_learns_the_phase_up_to_the_order_asked_never_the_start_models(monkeypatch, asked):
    # M2 Sep: the theory's astigmatism alone made its model order 2, so *phase* had no spherical aberration to
    # learn and the focus made up for it.  The order is the form's *Zernike order* -- auto the one a calibration
    # learns up to -- whatever the start model's
    from types import SimpleNamespace

    from smappy.calibrate import depth, insitu_run
    from smappy.calibrate.insitu import InSituSettings
    from smappy.calibrate.pupil import AUTO_ORDER
    optics = SimpleNamespace(NA=1.5, wavelength_nm=590.0, n_imm=1.518, n_cov=1.52, d_cov_nm=0.0,
                             pixel_size_nm=(110.0, 110.0))
    channel = SimpleNamespace(psf=SimpleNamespace(grid=SimpleNamespace(optics=optics), pupil=SimpleNamespace(na=1.43)))
    learned = SimpleNamespace(model=SimpleNamespace(channels=[channel]),
                              options={"psf": {"magnitude": "minimal", "zernike_order": 2}})
    monkeypatch.setattr(depth, "model_file", lambda cal: None)
    monkeypatch.setattr(depth, "model_of", lambda cal: learned)
    seen = {}

    class Stop(Exception):
        pass

    def run(paths, optics, model, *args, **kwargs):
        seen["order"] = model.order
        raise Stop
    monkeypatch.setattr(insitu_run, "run_insitu", run)
    cal = SimpleNamespace(parameters={"pupil": {"pupil": {}}})
    with pytest.raises(Stop):
        depth._insitu(cal, ["movie.tif"], CAMERA, 1.33, 590.0, "phase", InSituSettings(), 4, None, None, order=asked)
    assert seen["order"] == (AUTO_ORDER if asked is None else asked)


@pytest.mark.parametrize("microscope", [None, {"name": "Lens the other way", "values": {"astigmatism_nm": -73.0}}])
def test_a_pupil_handed_in_starts_with_its_own_astigmatism_not_the_entrys(movie_file, monkeypatch, microscope):
    # Spline 3D's *start from* = microscope hands the theory's pupil in: its Noll 6 was overwritten by the
    # recording's entry, and a movie whose metadata names no microscope stopped although the start had one
    import smappy.calibrate.insitu_run as run
    from smappy.calibrate.pupil import RunSettings
    path, _ = movie_file
    seen = {}

    class Seen(Exception):
        pass

    def start_shared(model, start_from, astigmatism_nm, wavelength_nm, pupil=None):
        seen["nm"] = astigmatism_nm
        raise Seen
    monkeypatch.setattr(run, "start_shared", start_shared)
    with pytest.raises(Seen):
        run.run_insitu([path], OPTICS_SETTINGS, small(), InSituModelSettings(focus_nm=500.0, max_rounds=1), SELECTION,
                       camera=replace(CAMERA, microscope=microscope), pupil=KEPT_MINIMAL,
                       run=RunSettings(save_model=False))
    assert seen["nm"] == 60.0
