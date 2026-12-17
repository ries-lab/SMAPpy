"""*4Pi beads* of the PSF calibration window: a DCIMG bead scan read through the channel layer, its beads
found and registered, the model's export fitted back to it, and the window's own section."""
from pathlib import Path

import numpy as np
import pytest
from smappy import fourpi
from smappy.calibrate.fourpi_beads import FourPiBeadSettings, bead_fits, scan_beads, scan_step_nm
from smappy.calibrate.pupil import PSFModelSettings
from smappy.channels import FourPiChannelsSettings, from_corners
from smappy.metadata import CameraMetadata

CAMERA = CameraMetadata(conversion=0.5, offset=100.0, pixelsize_um=0.1)


def _dcimg_scan(folder, cal, layout, beads_xy, step_nm=20.0, n=31, seed=0):
    """One DCIMG file per slice, the four channels on one chip, a ``Cell01.txt`` with the step, as the
    4Pi-SMS example's bead scans are written."""
    from tests.test_fourpi import _write_new_dcimg
    z = (np.arange(n) - (n - 1) // 2) * step_nm               # the stage raises the sample
    frame = np.repeat(np.arange(n), len(beads_xy))
    frames = fourpi.render_frames(cal, layout, frame, np.tile(beads_xy[:, 0], n), np.tile(beads_xy[:, 1], n),
                                  np.repeat(z, len(beads_xy)), 30000, phase0=0.4, n_frames=n, background=5,
                                  seed=seed, frame_shape=(48, 200))
    adu = (frames / CAMERA.adu_to_photons + CAMERA.offset).astype(np.uint16)
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(n):
        _write_new_dcimg(folder / f"Cell01_642_000_{k:03d}.dcimg", adu[k:k + 1], adu[k:k + 1, 23, :4])
    (folder / "Cell01.txt").write_text(f"10/22/2018\n# of frames: 1\n Step Size (um): {step_nm / 1000:.6f}\n"
                                       f"# of Steps: {n}\n", encoding="utf-8")
    return folder / "Cell01_642_000_000.dcimg", z


def _settings():
    return FourPiBeadSettings(channels=FourPiChannelsSettings(layout="typed", x_corners="4, 54, 104, 154",
                                                              y_corners="2, 2, 2, 2", width=44, height=44,
                                                              mirrored="3, 4"), roi_size=13)


def test_a_dcimg_bead_scan_gives_its_beads_its_registration_and_its_z_step(tmp_path):
    cal = fourpi.model_calibration()
    shift = np.eye(3)
    shift[:2, 2] = [0.6, -0.3]
    layout = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1]).with_maps(
        [np.eye(3), shift, np.eye(3), shift])
    xy = np.array([[12.0, 12.0], [31.0, 14.0], [14.0, 31.0], [30.0, 30.0]])
    path, z = _dcimg_scan(tmp_path / "beads", cal, layout, xy)
    assert scan_step_nm(path) == pytest.approx(20.0)
    beads, found, registration = scan_beads([path], _settings(), CAMERA)
    assert beads.data.shape[:4] == (4, 4, len(z), 1)
    assert np.allclose(beads.z_nm, z)
    assert registration.kind[1] == "affine"
    assert np.allclose(found.to_channel(1, [[22.0, 22.0]]), layout.to_channel(1, [[22.0, 22.0]]), atol=0.1)


def test_a_one_bead_scan_takes_its_registration_from_a_file_and_cuts_every_channel_there(tmp_path):
    """One bead, as each of the 2017 tubulin data's scans has: its own scan fixes no turn, so the maps come
    from a registration measured on a field of beads (*registration*: from a registration file), kept as the
    layout's, and every channel's box is cut where they put the bead."""
    from smappy.calibrate.fourpi_beads import ScanRegistrationSettings, fourpi_shown
    from smappy.channels import save_registration
    cal = fourpi.model_calibration()
    turn = np.eye(3)
    turn[:2, :2] = [[0.998, 0.02], [-0.02, 0.998]]
    turn[:2, 2] = [0.6, -0.3]
    geometry = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1])
    layout = geometry.with_maps([np.eye(3), turn, np.eye(3), turn])
    path, _ = _dcimg_scan(tmp_path / "beads", cal, layout, np.array([[30.0, 13.0]]))
    saved = tmp_path / "registration.json"
    save_registration(saved, layout, source="a field of beads")
    settings = _settings()
    settings.registration = ScanRegistrationSettings(source="file", path=str(saved))
    assert fourpi_shown(settings)["registration.path"] and not fourpi_shown(settings)["registration.beads"]
    beads, found, registration = scan_beads([path], settings, CAMERA)
    assert registration.kind[1:] == ["file"] * 3
    assert all(np.allclose(a, b) for a, b in zip(found.maps, layout.maps, strict=True))
    exact = np.array(beads.records[0]["exact_xy"])
    assert np.allclose(exact[1], layout.to_channel(1, [exact[0]])[0])
    with pytest.raises(ValueError, match="choose a channel registration"):
        settings.registration = ScanRegistrationSettings(source="file")
        scan_beads([path], settings, CAMERA)


def test_a_file_the_channels_do_not_fit_beside_a_scan_is_left_out_and_said_so(tmp_path):
    """A crop of one channel saved beside the DCIMG series in its folder, as the 2017 tubulin data's Cell03
    has: the scan is read without it, the progress says which file was left out and why, and a folder of
    nothing else is refused naming it."""
    import tifffile
    cal = fourpi.model_calibration()
    layout = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1])
    xy = np.array([[12.0, 12.0], [31.0, 14.0], [14.0, 31.0], [30.0, 30.0]])
    path, z = _dcimg_scan(tmp_path / "beads", cal, layout, xy)
    tifffile.imwrite(tmp_path / "beads" / "Cell01_642_000_000.tif", np.zeros((3, 44, 44), np.uint16))
    said = []
    beads, _, _ = scan_beads([tmp_path / "beads"], _settings(), CAMERA, progress=said.append)
    assert beads.data.shape[2] == len(z)
    assert any(line.startswith("left out Cell01_642_000_000.tif") for line in said)
    alone = tmp_path / "crop"
    alone.mkdir()
    tifffile.imwrite(alone / "crop.tif", np.zeros((3, 44, 44), np.uint16))
    with pytest.raises(ValueError, match="fit none of the scans -- crop.tif"):
        scan_beads([alone], _settings(), CAMERA)


def test_maps_given_to_the_pupil_learning_are_held_as_given(tmp_path, monkeypatch):
    """Beads that all sit in one place fix no turn of the channels: with ``maps`` the pupil model takes
    the registration as given and holds it, and its start does not replace it with the beads' centroids;
    without, it learns them from there."""
    from smappy.calibrate.fourpi_beads import learn

    import uipsf.workflows.fourpi as workflow
    cal = fourpi.model_calibration()
    layout = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1])
    path, _ = _dcimg_scan(tmp_path / "beads", cal, layout, np.array([[22.0, 22.0]]), n=9)
    beads, _, _ = scan_beads([path], _settings(), CAMERA)
    turn = np.eye(3)
    turn[:2, :2] = [[0.998, 0.02], [-0.02, 0.998]]
    turn[:2, 2] = [0.6, -0.3]
    seen = {}

    def capture(model, batch, start=None, **kwargs):
        seen.update(model=model, start=start, specs={s.name: s for s in model.specs(batch, start)})

    monkeypatch.setattr(workflow, "learn_fourpi", capture)
    learn(beads, NA=1.35, wavelength_nm=660, n_imm=1.406, pixel_size_nm=100, steps_rad=(0.0,),
          maps=[np.eye(3), turn, turn, turn])
    spec = seen["specs"]["ch1.transform"]
    assert spec.fixed and seen["start"]["transforms"] is None
    assert np.allclose(np.r_[np.asarray(spec.init, float), 1.0].reshape(3, 3), turn, atol=1e-6)
    learn(beads, NA=1.35, wavelength_nm=660, n_imm=1.406, pixel_size_nm=100, steps_rad=(0.0,))
    assert not seen["specs"]["ch1.transform"].fixed and seen["start"] is None


def test_beads_fitted_back_with_their_own_model_follow_the_stage(tmp_path):
    """The model that drew the beads, fitted back to them: z on the stage, slope one."""
    cal = fourpi.model_calibration()
    layout = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1])
    xy = np.array([[12.0, 12.0], [31.0, 14.0], [14.0, 31.0], [30.0, 30.0]])
    path, _ = _dcimg_scan(tmp_path / "beads", cal, layout, xy)
    beads, _, _ = scan_beads([path], _settings(), CAMERA)
    fits = bead_fits(beads, cal, box=13)
    assert all(abs(s - 1) < 0.05 for s in fits["slope"].values())
    assert all(abs(s - 1) < 0.02 for s in fits["phase_slope"].values())


def test_4pi_is_a_mode_whose_methods_are_the_pupil_model_the_bead_average_and_in_situ():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from smappy.calibrate.psf_window import PSFCalibrationWindow
    QApplication.instance() or QApplication([])
    window = PSFCalibrationWindow([])
    window.show()
    window.mode_box.setCurrentText("4Pi")
    assert window.method.key == "fourpi_pupil"                        # the pupil model, the default, in 4Pi
    assert not window.sections["4Pi"].isHidden() and window.sections["beads"].isHidden()
    assert window.use_button.text() == "Use in Spline 4Pi"
    window.method_box.setCurrentText("bead average")
    assert window.method.key == "fourpi_average"
    window.method_box.setCurrentText("pupil model (uiPSF)")
    assert window.method.key == "fourpi_pupil"
    assert not window.fourpi_form.fields["channels"].fields["x_corners"].isVisibleTo(window)
    window.fourpi_form.set(FourPiBeadSettings(channels=FourPiChannelsSettings(layout="typed")))
    window._show_fourpi()
    assert window.fourpi_form.fields["channels"].fields["x_corners"].isVisibleTo(window)
    # the magnitude modes are a Zernike magnitude's: hidden for the minimal model, shown for Zernikes (a row
    # under "more", folded, so its row's visibility is asked)
    form = window.fourpi_form
    modes_row = lambda: form.row_layouts["magnitude_modes"].isRowVisible(form.fields["magnitude_modes"])  # noqa: E731
    assert not modes_row()
    form.set(FourPiBeadSettings(channels=FourPiChannelsSettings(layout="typed"),
                                psf=PSFModelSettings(magnitude="symmetric")))
    window._show_fourpi()
    assert modes_row()
    # in situ has a 4Pi mode of its own (docs/4pi.md §27): its section, not the beads'
    window.sample_box.setCurrentText("blinking molecules in the sample (in situ)")
    assert [window.mode_box.itemText(i) for i in range(window.mode_box.count())] == ["Single channel", "4Pi"]
    window.choose("blinking molecules in the sample (in situ)", "insitu", "4Pi")
    assert window.method.key == "fourpi_insitu"
    assert not window.sections["4Pi in situ"].isHidden() and window.sections["4Pi"].isHidden()
    assert window.sections["in situ"].isHidden() and window.sections["beads"].isHidden()
    assert window.files_section.button.text() == "movies"
    assert window.fourpi_insitu_form.fields["fit_frames"].isVisibleTo(window)
    from smappy.calibrate.fourpi_insitu import FourPiInSituSettings
    window.fourpi_insitu_form.set(FourPiInSituSettings(localizations="fit.hdf5"))
    window._show_fourpi_insitu()
    assert not window.fourpi_insitu_form.fields["fit_frames"].isVisibleTo(window)
    # and back to beads, the pupil model in the 4Pi mode
    window.choose("beads in a z stack", "pupil", "4Pi")
    assert window.method.key == "fourpi_pupil"
    assert window.method_box.currentText() == "pupil model (uiPSF)"
    window.close()


def test_the_4pi_bead_average_gives_a_model_that_fits_its_beads(tmp_path):
    """The model-free 4Pi model from a DCIMG scan of one phase per slice, fitted back to the beads."""
    from smappy.calibrate.fourpi_beads import average_model
    cal = fourpi.model_calibration()
    layout = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1])
    xy = np.array([[12.3, 12.6], [31.4, 14.2], [14.7, 31.1], [30.2, 29.8]])
    path, _ = _dcimg_scan(tmp_path / "beads", cal, layout, xy, n=41)
    beads, found, registration = scan_beads([path], _settings(), CAMERA)
    model = average_model({"beads": beads, "layout": found, "registration": registration})
    assert model.period_nm == pytest.approx(cal.period_nm, rel=0.02)
    fits = bead_fits(beads, model, box=13)
    assert all(abs(s - 1) < 0.1 for s in fits["slope"].values())


def test_4pi_scans_added_in_one_channel_switch_the_window_to_4pi_and_are_refused_as_tiffs(tmp_path):
    """Quadrant .mat scans added in the single-channel mode: the window turns to the 4Pi mode, the only one
    that reads them; read as one channel's bead stack they are refused by name, not as a broken TIFF."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from smappy.calibrate.input import read_bead_stacks
    from smappy.calibrate.psf_window import PSFCalibrationWindow
    from tests.test_fourpi_channels import _write_quadrant_series
    paths = _write_quadrant_series(tmp_path, [np.zeros((4, 12, 12), np.uint16)] * 4, files=2)
    with pytest.raises(ValueError, match="4Pi scan"):
        read_bead_stacks(paths[0])
    QApplication.instance() or QApplication([])
    window = PSFCalibrationWindow([])
    assert window.mode_box.currentText() == "Single channel"
    window.add_paths([str(tmp_path)])
    assert window.mode_box.currentText() == "4Pi"
    window.close()


def test_a_beads_stack_is_its_scan_in_the_order_the_stacks_page_lists_them(tmp_path):
    """Scans added out of sorted order: each bead's ``stack`` is still its file's place on the Stacks page
    (`input.discover_acquisitions`), so its ring falls on its own scan.  In the order added, the 4Pi
    example's bead12_ beads were ringed on bead13_."""
    from smappy.calibrate.input import discover_acquisitions
    cal = fourpi.model_calibration()
    layout = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1])
    first = np.array([[12.0, 12.0], [31.0, 30.0]])
    second = np.array([[30.0, 13.0], [13.0, 31.0]])
    a, _ = _dcimg_scan(tmp_path / "a", cal, layout, first, n=11)
    b, _ = _dcimg_scan(tmp_path / "b", cal, layout, second, n=11, seed=1)
    beads, _, _ = scan_beads([b, a], _settings(), CAMERA)
    listed = [str(p) for p in discover_acquisitions([b, a])]
    for record in beads.records:
        expected = first if Path(record["path"]).parent.name == "a" else second
        assert listed[record["stack"]] == str(discover_acquisitions([record["path"]])[0])
        assert np.min(np.hypot(*(np.asarray(record["exact_xy"][0]) - expected).T)) < 1.0
    assert {r["stack"] for r in beads.records if Path(r["path"]).parent.name == "a"} == {0}


def _learnt_pupils():
    """A 4Pi model as the pupil model's fit holds it, with some magnitude, unfitted."""
    import types

    import torch

    import uipsf
    from uipsf.model.fourpi import FourPiModel
    from uipsf.params import Params
    optics = uipsf.Optics(NA=1.35, wavelength_nm=600, n_imm=1.406, n_med=1.406, pixel_size_nm=(129, 129))
    model = FourPiModel(uipsf.PupilGrid.build(optics, 32, device="cpu"), (13, 13), n_max=4, magnitude_n_max=2)
    batch = uipsf.Batch(data=torch.zeros(1, 4, 9, 13, 13), z_nm=torch.zeros(9), roi_xy=torch.zeros(1, 4, 2))
    start = {"xyz": torch.zeros(1, 3), "photons": torch.ones(1), "background": torch.zeros(1, 4)}
    values = Params(model.specs(batch, start), 1).physical()
    values["pupil.magnitude"] = torch.linspace(-0.1, 0.1, values["pupil.magnitude"].numel())
    shared = {k: v for k, v in values.items() if not k.startswith("emitter.")}
    return types.SimpleNamespace(model=model, shared=lambda: shared)


def test_the_pupils_page_draws_both_objectives_phase_and_magnitude():
    """The *Pupils* page: each objective's phase and magnitude over the aperture, and the coefficients."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from smappy.calibrate.fourpi_beads import draw_pupils
    figure = plt.figure()
    text = draw_pupils(figure, _learnt_pupils())
    titles = [ax.get_title() for ax in figure.axes]
    rows = [ax.get_ylabel() for ax in figure.axes]
    assert "upper" in rows and "lower" in rows and "mismatch" in rows and "magnitude" in text
    assert "phase (nm)" in titles and "magnitude" in titles
    assert "lower + upper(−k)" in titles and "lower − upper(−k)" in titles
    plt.close(figure)


def test_a_lower_pupil_that_is_the_upper_ones_twin_makes_the_same_psf_and_no_mismatch():
    """The pupils page's mismatch row: a lower pupil that is the upper one's twin (phase −(−1)^m c, magnitude
    (−1)^m c) gives both arms the same image at every height, and `arms_mismatch` is zero; the same
    coefficients in both arms are not compensated: astigmatism and spherical add up there, coma does not."""
    import torch
    from smappy.calibrate.fourpi_beads import arms_mismatch

    import uipsf
    from uipsf.model.fourpi import FourPiModel
    from uipsf.optics.zernike import noll_to_nm
    from uipsf.params import Params
    optics = uipsf.Optics(NA=1.35, wavelength_nm=600, n_imm=1.406, n_med=1.406, pixel_size_nm=(129, 129))
    model = FourPiModel(uipsf.PupilGrid.build(optics, 32, device="cpu"), (13, 13), n_max=4, magnitude_n_max=2,
                        kind="scalar")
    batch = uipsf.Batch(data=torch.zeros(1, 4, 9, 13, 13), z_nm=torch.zeros(9), roi_xy=torch.zeros(1, 4, 2))
    start = {"xyz": torch.zeros(1, 3), "photons": torch.ones(1), "background": torch.zeros(1, 4)}
    p = Params(model.specs(batch, start), 1).physical()
    up = model.pupils[0]
    rng = np.random.default_rng(3)
    for which, sign in (("phase", -1.0), ("magnitude", 1.0)):
        modes = getattr(up, f"{which}_modes")
        c = torch.tensor(rng.normal(0, 0.3 if which == "phase" else 0.05, len(modes)), dtype=p["fourpi.offset"].dtype)
        parity = torch.tensor([(-1.0) ** abs(noll_to_nm(j)[1]) for j in modes], dtype=c.dtype)
        p[f"pupil.{which}"], p[f"lo.pupil.{which}"] = c, sign * parity * c
    p["fourpi.offset"] = torch.zeros(3, dtype=p["fourpi.offset"].dtype)
    mismatch = arms_mismatch(model, p)
    assert np.nanmax(np.abs(mismatch["phase"])) < 1e-9 and np.nanmax(np.abs(mismatch["magnitude"])) < 1e-9
    z = torch.linspace(-600, 600, 7, dtype=p["fourpi.offset"].dtype)
    xyz = torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], -1)[None]
    with torch.no_grad():
        parts = model.images(p, xyz)
    np.testing.assert_allclose(parts[0, 1].numpy(), parts[0, 0].numpy(), atol=1e-6 * float(parts[0, 0].max()))

    p["lo.pupil.phase"] = p["pupil.phase"].clone()
    c = arms_mismatch(model, p)["phase_coefficients"]
    for j, v in c.items():
        expected = 2 * float(p["pupil.phase"][up.phase_modes.index(j)]) if noll_to_nm(j)[1] % 2 == 0 else 0.0
        assert v == pytest.approx(expected, abs=1e-12)


def test_the_beads_own_fringe_period_is_measured_without_any_optics(tmp_path):
    """Beads drawn with a 260 nm fringe give 260 nm back from their scan alone (`beads_period_nm`)."""
    from smappy.calibrate.fourpi_beads import beads_period_nm
    cal = fourpi.model_calibration(period_nm=260.0)
    layout = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1])
    xy = np.array([[12.0, 12.0], [31.0, 14.0], [14.0, 31.0], [30.0, 30.0]])
    path, _ = _dcimg_scan(tmp_path / "beads", cal, layout, xy)
    beads, _, _ = scan_beads([path], _settings(), CAMERA)
    assert beads_period_nm(beads) == pytest.approx(260.0, rel=0.02)


def test_a_pupil_model_whose_fringe_is_not_its_beads_is_said_to_have_the_wrong_optics(tmp_path):
    """The check after a pupil model's learning: within 8 % nothing is said -- uiPSF's 4Pi example learnt
    with its own optics came to 264.1 nm against its beads' 251; uiPSF's 4Pi example learnt
    with the 4Pi-SMS optics (279.5 nm against its beads' 251) names the period, the beads' and the emission,
    and the 4Pi methods' finish puts it where the window shows it (`check_period`) (`Run.extra["warning"]`)."""
    from smappy.calibrate.fourpi_beads import period_mismatch
    from smappy.calibrate.psf_methods import FourPiPupil, Run
    assert period_mismatch(255.0, 251.0) is None
    assert period_mismatch(264.1, 251.0) is None
    said = period_mismatch(279.5, 251.0, 660.0)
    assert "279.5 nm" in said and "11% longer" in said and "251.0 nm" in said and "660 nm" in said
    assert "shorter" in period_mismatch(230.0, 251.0)
    layout = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1])
    xy = np.array([[12.0, 12.0], [31.0, 14.0], [14.0, 31.0], [30.0, 30.0]])
    path, _ = _dcimg_scan(tmp_path / "beads", fourpi.model_calibration(period_nm=260.0), layout, xy)
    beads, found, _ = scan_beads([path], _settings(), CAMERA)
    # a model as a pupil model with the wrong emission would come out: its fringe 12 % long
    run = Run({"fit": object(), "found": {"beads": beads, "layout": found}, "excluded": [],
               "settings": _settings(), "wavelength_nm": 660.0,
               "calibration": fourpi.model_calibration(period_nm=291.0)}, False)
    assert "12% longer" in FourPiPupil().check_period(run) == run.extra["warning"]
    run.result["calibration"] = fourpi.model_calibration(period_nm=262.0)
    assert FourPiPupil().check_period(run) is None


def test_beads_closer_than_the_isolation_are_both_left_out():
    from smappy.calibrate.fourpi_beads import isolated
    kept = isolated(np.array([[10.0, 10.0], [15.0, 10.0], [60.0, 60.0]]), 21)
    assert kept.tolist() == [[60.0, 60.0]]
    assert len(isolated(np.zeros((0, 2)), 21)) == 0


def test_a_bead_far_brighter_or_dimmer_than_the_median_is_an_outlier():
    from smappy.calibrate.fourpi_beads import FourPiBeads, brightness_outliers
    light = [100, 110, 90, 105, 400, 20]
    beads = FourPiBeads(np.zeros((6, 1, 1, 1, 1, 1)), np.zeros((6, 1, 2)), np.zeros(1),
                        [{"brightness": b} for b in light])
    assert brightness_outliers(beads, 2.5) == [4, 5]
    assert brightness_outliers(beads, 0) == []


def test_the_4pi_form_learns_the_minimal_model_with_one_gamma_and_shows_what_it_reads():
    """The 4Pi form's PSF model is one objective's minimal model (docs/4pi.md §23): cos θ^γ, one γ for both
    objectives, σ round over the pixel's blur; no SAF damping (index-matched), and magnitude modes only for a
    Zernike magnitude."""
    from smappy.calibrate.fourpi_beads import fourpi_shown
    settings = FourPiBeadSettings()
    assert settings.psf == PSFModelSettings() and settings.psf.magnitude == "minimal"
    assert settings.psf.blur == "round" and settings.psf.pixel_blur and settings.same_magnitude
    shown = fourpi_shown(settings)
    assert not shown["psf.saf_damping"] and not shown["magnitude_modes"] and not shown["channels.x_corners"]
    for magnitude, modes in (("symmetric", True), ("free", True), ("fixed", False)):
        assert fourpi_shown(FourPiBeadSettings(psf=PSFModelSettings(magnitude=magnitude)))["magnitude_modes"] is modes
    assert shown["psf.learn_n_med"] and fourpi_shown(settings, ring=True)["psf.saf_damping"]


def test_the_4pi_buffer_is_index_matched_on_auto_and_typed_or_learnt_otherwise():
    """The microscope's *sample index* on auto keeps each mode's assumption -- water for one objective, the
    immersion's for 4Pi -- and typed it is the 4Pi buffer's, which *learn sample index* starts from, one for both
    objectives (docs/4pi.md §24)."""
    from types import SimpleNamespace

    from smappy.calibrate.pupil import OpticsSettings

    import uipsf
    from uipsf.model import make_pupil, pupil_grid
    from uipsf.model.fourpi import FourPiModel
    assert OpticsSettings().sample_index() == 1.33 and OpticsSettings().sample_index(True, 1.406) == 1.406
    assert OpticsSettings(n_medium=1.34).sample_index(True, 1.406) == 1.34
    optics = uipsf.Optics(NA=1.35, wavelength_nm=600, n_imm=1.406, n_med=1.33, pixel_size_nm=(129, 129))
    spec = SimpleNamespace(order=4, magnitude="minimal", saf_damping=True, learn_na=False)
    g = pupil_grid(optics, spec, size=32, device="cpu")
    pupils = [make_pupil(optics, spec, grid=g) for _ in range(2)]
    model = FourPiModel(g, (11, 11), pupils=pupils, n_max=4, same_magnitude=True, learn_n_med=True)
    names = [s.name for s in model.psf_up.specs()]
    assert "optics.n_med" in names and "pupil.ring_h" in names and "optics.n_med" in model.psf_names()
    assert float(next(s for s in model.psf_up.specs() if s.name == "optics.n_med").init) == 1.33


def test_the_magnitude_modes_are_read_as_noll_indices():
    from smappy.calibrate.fourpi_beads import FourPiBeadSettings, magnitude_modes_of
    assert magnitude_modes_of(FourPiBeadSettings()) is None
    assert magnitude_modes_of(FourPiBeadSettings(magnitude_modes="11, 4")) == [4, 11]
    assert magnitude_modes_of(FourPiBeadSettings(magnitude_modes="none")) == []
    assert magnitude_modes_of(FourPiBeadSettings(magnitude_modes="")) == []         # empty: flat, not auto
    with pytest.raises(ValueError, match="Noll 2"):
        magnitude_modes_of(FourPiBeadSettings(magnitude_modes="1, 4"))


def test_a_round_blur_is_one_sigma_for_both_axes_and_blurs_both():
    """``round_sigma``: ``psf.sigma`` one value, the image the same as with that σ given for x and y."""
    import torch

    import uipsf
    from uipsf.model.fourpi import FourPiModel
    from uipsf.params import Params
    optics = uipsf.Optics(NA=1.35, wavelength_nm=600, n_imm=1.406, n_med=1.406, pixel_size_nm=(129, 129))
    grid = uipsf.PupilGrid.build(optics, 32, device="cpu")
    batch = uipsf.Batch(data=torch.zeros(1, 4, 3, 13, 13), z_nm=torch.zeros(3), roi_xy=torch.zeros(1, 4, 2))
    start = {"xyz": torch.zeros(1, 3), "photons": torch.ones(1), "background": torch.zeros(1, 4)}
    images = []
    for round_sigma in (True, False):
        model = FourPiModel(grid, (13, 13), n_phases=3, n_max=4, round_sigma=round_sigma, sigma_nm=(70.0, 70.0))
        values = Params(model.specs(batch, start), 1).physical()
        assert values["psf.sigma"].shape == ((1,) if round_sigma else (2,))
        xyz = torch.zeros(3, 3)
        images.append(model.channel_images(values, xyz, torch.zeros(3)))
    assert torch.allclose(images[0], images[1], atol=1e-6)


def test_the_learning_estimate_counts_only_the_beads_not_marked_out_and_marks_the_outliers():
    from smappy.calibrate.fourpi_beads import FourPiBeads
    from smappy.calibrate.psf_methods import Detected, FourPiPupil
    beads = FourPiBeads(np.zeros((10, 4, 101, 3, 1, 1)), np.zeros((10, 4, 2)), np.zeros(101),
                        [{"brightness": 1.0}] * 10)
    detected = Detected({"beads": beads, "outliers": [3]}, "10 beads")
    method = FourPiPupil()
    assert method.detected_marks(detected) == {3: "exclude"}
    every, fewer = method.seconds(detected, {}), method.seconds(detected, {b: "exclude" for b in range(5)})
    assert 60 < every < 200 and fewer < every            # ten beads of 101 slices x 3 steps: about 2 min
    assert "learning takes about" in method.detected_text(detected, {})


def test_maps_learnt_from_beads_in_one_corner_start_from_the_scans_registration(tmp_path, monkeypatch):
    """The scan's registration saw every bead; the learning only those kept.  It is the learnt maps' start
    (not held), and a run whose beads sit in one part of the field says so."""
    from smappy.calibrate import fourpi_beads
    from smappy.calibrate.fourpi_beads import FourPiBeads, coverage_warning
    cal = fourpi.model_calibration()
    layout = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1])
    xy = np.array([[12.0, 12.0], [31.0, 14.0], [14.0, 31.0], [30.0, 30.0]])
    path, _ = _dcimg_scan(tmp_path / "beads", cal, layout, xy, n=9)
    beads, found, registration = scan_beads([path], _settings(), CAMERA)
    assert coverage_warning(beads, found, registration, True) is None
    corner = FourPiBeads(beads.data[:2], beads.roi_xy[:2], beads.z_nm, beads.records[:2])
    said = coverage_warning(corner, found, registration, True)
    assert "2 beads" in said and "registration of 4 beads" in said and "peak threshold" in said
    seen = {}

    def learn_fourpi(model, batch, progress=None, cancel=None, values=None, start=None):
        seen["start"], seen["fixed"] = start, not model.fit_transform
        return None
    import uipsf.workflows.fourpi as workflow
    monkeypatch.setattr(workflow, "learn_fourpi", learn_fourpi)
    fourpi_beads.learn(corner, NA=1.35, wavelength_nm=600.0, n_imm=1.406, pixel_size_nm=100.0, steps_rad=(0.0,),
                       start_maps=found.maps)
    assert not seen["fixed"]
    assert all(np.allclose(s, m) for s, m in zip(seen["start"]["transforms"], found.maps[1:], strict=True))


def _capture_scan(folder, n=31, step_nm=20.0):
    """A 4Pi bead scan as the Vienna 4Pi's software writes it (`tests.test_fourpi_capture.write_capture`),
    so the camera and the layout are read from it with nothing typed."""
    from tests.test_fourpi_capture import write_capture
    quadrants, size = [(4, 2), (54, 2), (104, 2), (154, 2)], 44
    layout = from_corners([x for x, _ in quadrants], [y for _, y in quadrants], size, size, flip_x=[0, 0, 1, 1])
    xy = np.array([[12.3, 12.6], [31.4, 14.2], [14.7, 31.1], [30.2, 29.8]])
    z = (np.arange(n) - (n - 1) // 2) * step_nm               # the stage raises the sample
    photons = fourpi.render_frames(fourpi.model_calibration(), layout, np.repeat(np.arange(n), len(xy)),
                                   np.tile(xy[:, 0], n), np.tile(xy[:, 1], n), np.repeat(z, len(xy)), 30000,
                                   phase0=0.4, n_frames=n, background=5, seed=0, frame_shape=(48, 200))
    adu = (photons / 0.24 + 100).astype(np.uint16)
    return write_capture(folder, adu, quadrants, size=size, roi=(0, 1004), step_um=step_nm / 1000)


def _draw(page):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    if page.table is not None:
        return len(page.table()[1])
    figure = Figure()
    chosen = {k: (v if isinstance(v, bool) else list(v)[0]) for k, v in (page.controls or {}).items()}
    page.draw(figure, [], set(), chosen) if page.controls else page.draw(figure, [], set())
    return len(figure.axes)


def test_a_saved_4pi_bead_average_opens_again_with_its_pages_table_and_settings(tmp_path):
    """A 4Pi bead average saved by the plugin keeps its run (`saved_run`): opened again without the scan its
    pages draw as the run's did, its beads are in the table, its 4Pi settings come back, and the window opens
    it in the 4Pi mode.  Before December 2026 a 4Pi calibration kept no run and could not be looked at again."""
    import shutil

    from smappy.calibrate import saved_run
    from smappy.plugins import Context, get, settings_from
    folder = _capture_scan(tmp_path / "interference001")
    cls = get("Localize/PSF calibration")
    result = cls().run(Context(), settings_from(cls.Settings, {
        "stacks": str(folder), "method": "average", "mode": "4Pi", "fourpi.roi_size": 13,
        "save_as": str(tmp_path / "beads_4pi.h5")}))
    path = tmp_path / "beads_4pi.h5"
    assert result.data["saved"] == str(path)
    run = saved_run.load(path)
    record = run.result.record
    assert (record["method"], record["mode"], record["sample"]) == ("average", "4Pi", "beads in a z stack")
    assert isinstance(run.result.calibration, fourpi.FourPiCalibration)
    drawn = {p.title: _draw(p) for p in saved_run.ENTRY.pages(run)}
    assert set(drawn) == {"Model", "z against the stage", "Modulation", "Parameters"}
    assert drawn["z against the stage"] > 0 and drawn["Modulation"] == 2 and drawn["Parameters"] > 0
    fits = record["fourpi"]["fits"]
    assert all(abs(s - 1) < 0.1 for s in fits["slope"].values())
    assert len(saved_run.ENTRY.rows(run, {})) == len(record["rows"]) == 4
    assert saved_run.settings_of(record)["fourpi"].roi_size == 13
    assert "beads" in saved_run.ENTRY.summary(run)

    # the window: the 4Pi mode, the bead average, its pages; the scan found where it was
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from smappy.calibrate.psf_window import PSFCalibrationWindow
    QApplication.instance() or QApplication([])
    window = PSFCalibrationWindow([])
    try:
        assert window.open_calibration(path)
        assert window.mode_box.currentText() == "4Pi" and window.method.key == "fourpi_average"
        assert window.fourpi_form.value().roi_size == 13 and len(window.paths) == 1
        assert "Modulation" in [window.tabs.tabText(i) for i in range(window.tabs.count())]
        assert window.bead_table.rowCount() == 4
        # without its scan, Cancel to the question where it is now: the pages alone; Browse stacks... says why
        shutil.rmtree(folder)
        window._ask = lambda box: [b.click() for b in box.buttons()
                                   if box.buttonRole(b) == box.ButtonRole.RejectRole]
        assert window.open_calibration(path) and window.paths == []
        assert window.tabs.count() >= 4
    finally:
        window.close()


def test_the_pupils_page_draws_the_same_from_the_numbers_a_saved_run_keeps(tmp_path):
    """*Pupils* of a learnt model and of the numbers kept of it (`pupil_values`, through the saved run's
    HDF5 tree) are the same figure: the same axes, titles and images."""
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from smappy.calibrate import saved_run
    from smappy.calibrate.fourpi_beads import draw_pupil_values, draw_pupils, pupil_values
    fit = _learnt_pupils()
    with h5py.File(tmp_path / "t.h5", "w") as f:
        saved_run._put(f, "pupils", pupil_values(fit))
    with h5py.File(tmp_path / "t.h5", "r") as f:
        kept = saved_run._get(f["pupils"])
    live, again = Figure(), Figure()
    draw_pupils(live, fit, "nm")
    draw_pupil_values(again, kept, "nm")
    assert [a.get_title() for a in live.axes] == [a.get_title() for a in again.axes]
    for a, b in zip(live.axes, again.axes, strict=True):
        for x, y in zip(a.get_images(), b.get_images(), strict=True):
            assert np.allclose(np.ma.filled(x.get_array(), np.nan), np.ma.filled(y.get_array(), np.nan),
                               equal_nan=True)
