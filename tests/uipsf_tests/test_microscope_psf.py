"""The microscope's PSF (`smappy.calibrate.microscope_psf`): a pupil kept with a microscope's entry, drawn again
from its description (`uipsf.export.from_description`) into a spline Spline 3D fits with, and drawn at depth by
its *focus* as a bead model is."""
import json
import os
import sys

import numpy as np
import pytest
import torch
from smappy import camera_db, microscope_db
from smappy.calibrate import depth
from smappy.calibrate import microscope_psf as mpsf

import uipsf
from uipsf.export import LearnedPSF, describe, from_description
from uipsf.workflows import BeadSettings, PSFModelSettings, bead_model

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from test_microscope_db import M2_BEADS  # noqa: E402
from test_microscope_manager import a_tiff  # noqa: E402

OPTICS = uipsf.Optics(NA=1.43, wavelength_nm=680, n_imm=1.518, n_med=1.33, pixel_size_nm=(127.0, 116.0))
ROI = 17


def _model(magnitude: str) -> LearnedPSF:
    """An astigmatic bead model, as a bead calibration learns it, with every value set."""
    model = bead_model(OPTICS, BeadSettings(psf=PSFModelSettings(zernike_order=4, magnitude=magnitude)),
                       (ROI, ROI), z_max_nm=1000, device="cpu", dtype=torch.float64)
    pupil = model.psf.pupil
    phase = torch.zeros(len(pupil.phase_modes), dtype=torch.float64)
    phase[:4] = torch.tensor([0.8, -0.2, 0.15, 0.1])
    shared = {spec.name: torch.as_tensor(spec.init, dtype=torch.float64).expand(spec.shape).clone()
              for spec in model.psf.specs()}
    shared.update({"pupil.phase": phase, "psf.sigma": torch.tensor([40.0], dtype=torch.float64)})
    if magnitude == "minimal":
        shared["pupil.gamma"] = torch.tensor(0.3, dtype=torch.float64)
    else:
        shared["pupil.magnitude"] = 0.05 * torch.ones(len(pupil.magnitude_modes), dtype=torch.float64)
    return LearnedPSF(model, shared, {}, describe(model))


@pytest.mark.parametrize("magnitude", ["minimal", "symmetric"])
def test_a_pupils_description_draws_the_psf_it_describes(magnitude):
    learned = _model(magnitude)
    psf = learned.model.channels[0].psf
    description = psf.describe(learned.shared)
    again = from_description(description, OPTICS, roi_px=ROI, upsample=psf.upsample, pupil_size=psf.grid.size)
    xyz = np.array([[0.0, 0.0, -500.0], [20.0, -10.0, 0.0], [0.0, 30.0, 600.0]])
    # to the rounding of the description (the phase to a thousandth of a nm)
    expected = learned.psf(xyz, ROI)
    assert float((again.psf(xyz, ROI) - expected).abs().max()) < 1e-4 * float(expected.max())
    # and it describes itself as it was described: what is kept is what is drawn
    back = again.model.channels[0].psf.describe(again.shared)
    assert back["phase_nm"] == description["phase_nm"] and back.get("gamma") == description.get("gamma")
    # drawn at another emission, the phase is the same wavefront in nm, not the same radians
    red = from_description(description, uipsf.Optics(**{**OPTICS.__dict__, "wavelength_nm": 600.0}), ROI)
    j = red.model.channels[0].psf.pupil.phase_modes.index(5)
    assert float(red.shared["pupil.phase"][j]) == pytest.approx(0.8 * 680 / 600, rel=1e-3)


@pytest.fixture
def config(tmp_path, monkeypatch):
    from smappy import config as settings
    monkeypatch.setenv("SMAPPY_CONFIG_DIR", str(tmp_path / "config"))
    settings.load(reload=True)
    camera_db.database(reload=True)
    microscope_db.database(reload=True)
    yield tmp_path / "config"
    monkeypatch.undo()
    # a fit's file recognised here is the "last used" microscope: read the session's again, so that a later
    # test of an unrecognised file is not given M2 as a stand-in
    settings.load(reload=True)
    camera_db.database(reload=True)
    microscope_db.database(reload=True)


def _keep(tmp_path):
    """M2's pupil kept from the minimal model, and a file of its beads' state."""
    learned = _model("minimal")
    pupil = dict(learned.model.channels[0].psf.describe(learned.shared), source="beads_3dcal.h5",
                 date="2026-08-29")
    data = a_tiff(tmp_path / "movie_MMStack.ome.tif", M2_BEADS)
    from smappy.io.tiff import open_stack
    from smappy.plugins.fit import CameraSettings
    scope = CameraSettings().resolve(open_stack(data), require=False).microscope
    microscope_db.keep_pupil(scope, pupil)
    return data, scope


def test_the_microscopes_pupil_is_a_calibration_drawn_once_and_drawn_again_at_depth(tmp_path, config):
    data, scope = _keep(tmp_path)
    path = mpsf.calibration_path(scope, em_on=True)
    assert path.parent == config / mpsf.MICROSCOPE_FOLDER and path.name.startswith("M2_3DA_on")
    written = path.stat().st_mtime_ns
    assert mpsf.calibration_path(scope, em_on=True).stat().st_mtime_ns == written     # drawn once
    from smappy.io.calibration import load_spline_calibration
    cal = load_spline_calibration(path)
    record = cal.parameters["pupil"]
    # the file's emission (its 700/100) and the pixel of its lens state, the beads' medium
    assert record["optics"]["wavelength_nm"] == 700.0 and record["optics"]["pixel_size_nm"] == [127.0, 116.0]
    assert record["key"] == "3DA: on · far red" and cal.parameters["microscope"]["name"] == "M2"
    assert cal.dz == mpsf.DZ_NM and cal.em_on is True
    # *focus* draws it at depth as it draws a bead model: z the height above the coverslip
    assert depth.has_model(cal) and depth.model_file(cal) is None
    drawn = depth.at_depth(cal, 1000.0)
    assert 600 < depth.in_focus(drawn) < 1000                  # the plane in focus below the focus, in water


def test_spline_3d_offers_the_microscopes_pupil_and_fits_with_its_file(tmp_path, config):
    from smappy.plugins.fit import SplineFit
    data, _ = _keep(tmp_path)
    plugin = SplineFit()
    settings = plugin.Settings()
    settings.source.path = data
    state = plugin.describe(None, settings)
    assert "none listed" in state.hints["model.calibration"] and "in situ" in state.notice.text
    settings.model.source = mpsf.MICROSCOPE
    state = plugin.describe(None, settings)
    assert "M2's pupil, 3DA: on" in state.hints["model.calibration"] and not state.active["model.calibration"]
    assert state.shown["model.focus"]                         # it has a model to draw at depth
    said = []
    resolved = plugin.with_calibration(settings, type("Ctx", (), {"report": said.append})())
    assert resolved.model.calibration.endswith("_3dcal.h5") and "M2's pupil" in said[0]
    # with no listed calibration, auto says the pupil is there
    settings.model.source = ""
    with pytest.raises(ValueError, match="the microscope's pupil"):
        plugin.with_calibration(settings)


def test_simulate_offers_every_kept_pupil_and_draws_it_at_its_pixel(tmp_path, config):
    from smappy.plugins.simulate import Simulate
    _keep(tmp_path)
    value, label = mpsf.choices()[0]
    assert value == "microscope:M2:3DA: on · far red" and "M2's pupil" in label
    plugin = Simulate()
    settings = plugin.Settings()
    settings.optics.pixelsize_nm = 110.0
    settings.optics.calibration = value
    path = plugin.react("optics.calibration", settings)["optics.calibration"]
    from smappy.io.calibration import load_spline_calibration
    record = load_spline_calibration(path).parameters["pupil"]
    assert record["optics"]["pixel_size_nm"] == [110.0, 110.0]
    assert json.loads(json.dumps(record["pupil"]))["gamma"] == pytest.approx(0.3)


THEORY_SCOPE = {"name": "No-beads scope", "states": {},
                "values": {"NA": 1.43, "astigmatism_nm": 80.0, "gamma": 0.25, "pixel_nm": [127.0, 116.0],
                           "wavelength_nm": 680.0, "n_immersion": 1.518}}


def test_a_microscope_without_a_pupil_is_drawn_from_the_theory_of_its_optics(config):
    rec = mpsf.record(THEORY_SCOPE)
    pupil = rec["pupil"]
    assert pupil["kind"] == "minimal" and pupil["phase_nm"] == {"6": 80.0} and pupil["gamma"] == 0.25
    assert rec["theory"] and any("γ 0.25" in line for line in rec["theory"])
    cal = mpsf.calibration(rec)
    assert mpsf.is_theory(cal) and "optics in theory" in cal.parameters["source"]
    # the astigmatism the entry gives: a spot wider in x on one side of focus and in y on the other
    psf = mpsf.learned(rec)
    images = psf.psf(np.array([[0.0, 0.0, -400.0], [0.0, 0.0, 400.0]]), mpsf.ROI_PX).numpy()
    axis = np.arange(mpsf.ROI_PX) - mpsf.ROI_PX // 2

    def widths(image):
        return [float(np.sqrt((image.sum(a) * axis ** 2).sum() / image.sum())) for a in (0, 1)]
    (x0, y0), (x1, y1) = widths(images[0]), widths(images[1])
    assert (x0 - y0) * (x1 - y1) < 0
    # depth draws it at depth as it draws a kept pupil: it is a model
    assert depth.has_model(cal)


def test_the_theory_says_what_it_lacks_and_refuses_without_an_na(config):
    bare = {**THEORY_SCOPE, "values": {k: v for k, v in THEORY_SCOPE["values"].items()
                                       if k not in ("gamma", "astigmatism_nm")}}
    rec = mpsf.record(bare)
    assert rec["pupil"]["gamma"] == mpsf.NOMINAL_GAMMA and rec["pupil"]["phase_nm"] == {}
    assert any("nominal" in line for line in rec["theory"]) and any("z's sign" in line for line in rec["theory"])
    with pytest.raises(ValueError, match="no NA"):
        mpsf.record({**THEORY_SCOPE, "values": {"pixel_nm": 100.0, "wavelength_nm": 680.0}})


def test_the_forms_nominal_gamma_is_uipsfs():
    from uipsf.model.build import NOMINAL_GAMMA
    assert mpsf.NOMINAL_GAMMA == NOMINAL_GAMMA


def test_spline_3d_offers_the_theory_says_it_is_one_and_asks_to_learn(config, monkeypatch, tmp_path):
    from smappy.plugins import Context, FormState
    from smappy.plugins.fit import SourceSettings, SplineFit, SplineFitSettings, SplineModelSettings
    monkeypatch.setattr(SplineFit, "_scope", lambda self, settings: (THEORY_SCOPE, False))
    plugin = SplineFit()
    movie = tmp_path / "movie.tif"
    movie.write_bytes(b"")
    settings = SplineFitSettings(source=SourceSettings(path=str(movie)),
                                 model=SplineModelSettings(source=mpsf.MICROSCOPE))
    value, label = plugin._microscope_choice(settings)
    assert value == mpsf.MICROSCOPE and "in theory" in label
    state = FormState()
    plugin._theory_notice(settings, state)
    assert state.notice is not None and "in situ" in state.notice.text
    learning = SplineFitSettings(source=settings.source, model=SplineModelSettings(source="insitu"))
    quiet = FormState()
    plugin._theory_notice(learning, quiet)
    assert quiet.notice is None                                      # learning: nothing to say
    ctx = Context()
    used = plugin.with_calibration(settings, ctx)
    assert used.model.calibration.endswith("_3dcal.h5") and "theory" in used.model.calibration
    assert any("in theory" in w and "γ 0.25" in w for w in ctx.warnings)


def _in_orange(scope):
    """``scope`` as a file taken in another colour, for which no pupil is kept, on a microscope whose entry
    gives no astigmatism (M2's does: a microscope added by a user need not)."""
    values = {k: v for k, v in (scope.get("values") or {}).items() if k != "astigmatism_nm"}
    return dict(scope, channels=[dict(c, wavelength_nm=580.0) for c in scope.get("channels") or [{}]],
                values=dict(values, wavelength_nm=580.0))


def test_the_theory_takes_the_astigmatism_of_a_pupil_kept_in_another_colour(tmp_path, config):
    _, scope = _keep(tmp_path)
    kept = microscope_db.pupil_of(scope)
    orange = _in_orange(scope)
    assert microscope_db.pupil_of(orange) is None                        # never another colour's pupil
    rec = mpsf.record(orange)
    assert rec["theory"] and rec["pupil"]["phase_nm"] == {"6": round(kept["phase_nm"]["6"], 3)}
    assert any("the pupil M2 keeps for 3DA: on" in line for line in rec["theory"])
    # another state of the 3D lens is not this one's: its astigmatism is the lens's
    off = dict(orange, states={k: "off" for k in orange.get("states") or {}})
    assert off["states"] != orange["states"]
    assert "6" not in mpsf.record(off)["pupil"]["phase_nm"]


def test_the_theory_takes_the_astigmatism_of_the_newest_pupil_calibration_listed(tmp_path, config):
    from smappy import calibration_list
    from smappy.io.calibration import save_spline_calibration
    _, scope = _keep(tmp_path)
    microscope_db.database(reload=True)
    entry = microscope_db.database().get("M2")
    entry.pupils.clear()                                                 # nothing kept: only the list
    cal = mpsf.calibration(mpsf.record(scope))
    for day, rad in (("2026-05-01", 0.9), ("2026-08-01", -0.3)):
        cal.parameters = dict(cal.parameters, zernikes=[{"phase": [[5, 0.1, 0.0], [6, rad, 0.0]]}],
                              microscope=dict(scope))
        cal.parameters.pop("pupil", None)
        path = tmp_path / f"beads_{day}_3dcal.h5"
        save_spline_calibration(path, cal, overwrite=True)
        calibration_list.add(path, microscope=scope, made=day, method="pupil model")
    nm, where = mpsf.earlier_astigmatism(_in_orange(scope), 580.0)
    assert nm == pytest.approx(-0.3 * 700.0 / (2 * np.pi), rel=1e-6) and "2026-08-01" in where


SPLIT = {"name": "Split scope", "states": {}, "channels": [{"side": "left", "wavelength_nm": 670.0},
                                                           {"side": "right", "wavelength_nm": 710.0}],
         "values": {"NA": 1.43, "astigmatism_nm": 80.0, "pixel_nm": [127.0, 116.0], "n_immersion": 1.518}}


def test_a_mirrored_arm_sees_the_pupil_mirrored():
    # every mode to order 4 on a grid, turned over as an image is, against the signs `_mirrored` gives it
    from uipsf.optics.zernike import zernike
    xy = np.linspace(-0.7, 0.7, 9)
    x, y = np.meshgrid(xy, xy)
    rho, phi = np.hypot(x, y), np.arctan2(y, x)
    for axis, (mx, my) in ((0, (-x, y)), (1, (x, -y))):
        signs = mpsf._mirrored({"phase_nm": {str(j): 1.0 for j in range(2, 16)}}, axis)["phase_nm"]
        for j in range(2, 16):
            z = zernike(j, rho, phi)
            turned = zernike(j, rho, np.arctan2(my, mx))
            assert np.allclose(turned, signs[str(j)] * z, atol=1e-9), (axis, j)


def test_two_arms_are_a_dual_calibration_in_theory_drawn_again_at_depth(config):
    from smappy.calibrate.dual import load_dual_color_calibration, split_geometry
    geometry = split_geometry("right-left mirrored", "left", (100, 200))
    rec = mpsf.dual_record(SPLIT, "right-left mirrored", "left")
    path = mpsf.dual_calibration_path(rec, geometry, False)
    assert path == mpsf.dual_path_for(rec, geometry, False) and path.is_file()
    dual = load_dual_color_calibration(path)
    assert mpsf.is_theory(dual.main) and not mpsf.sign_unknown(rec)
    # half the light each, the redder arm the wider
    norm = [c.parameters["photon_normalization"] for c in (dual.main, dual.secondary)]
    assert norm[0] == pytest.approx(norm[1], rel=0.05)
    k = int(round(dual.main.z0))
    peak = [c.psf[k].max() / c.psf[k].sum() for c in (dual.main, dual.secondary)]
    assert peak[0] > peak[1]
    # the split's nominal map: the mirrored half's far edge on the main's near one
    assert np.allclose(dual.to_reference([[199.0, 40.0], [150.0, 7.0]]), [[0.0, 40.0], [49.0, 7.0]])
    model = depth.model_of(dual.main, channels=2)
    assert model.model.n_channels == 2
    with pytest.raises(ValueError, match="2 channel"):
        depth.model_of(dual.main)
    deep = depth.dual_depth_calibration(dual, 600.0)
    assert deep.main.parameters["sample_depth"]["focus_nm"] == 600.0
    # the other half as the main one: its own emission first
    turned = mpsf.dual_record(SPLIT, "right-left", "right")["channels"]
    assert [r["optics"]["wavelength_nm"] for r in turned] == [710, 670]


def test_the_edge_is_read_from_either_channel(config):
    # molecules on and above the coverslip, seen in the second channel alone: its own spline finds the focus
    from smappy.calibrate.dual import load_dual_color_calibration, split_geometry
    geometry = split_geometry("right-left", "left", (100, 200))
    dual = load_dual_color_calibration(mpsf.dual_calibration_path(mpsf.dual_record(SPLIT, "right-left", "left"),
                                                                  geometry, False))
    learned = depth.model_of(dual.main, channels=2)
    model, shared = depth.with_medium(learned, None)
    rng = np.random.default_rng(1)
    heights = np.r_[np.zeros(150), rng.uniform(0, 700, 350)]
    images = depth.draw(model, shared, 500.0, heights, 15, channel=1)
    images = rng.poisson(np.maximum(images, 0) * 2 * 4000 + 5).astype(np.float32)
    found = depth.auto_focus(dual.secondary, images, None, learned=learned, channel=1)
    assert found.focus_nm == pytest.approx(500, abs=40)
