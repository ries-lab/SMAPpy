"""4Pi from beads: the coherent two-objective model, its start, its fit and its export (docs/4pi.md, M5)."""
import math

import numpy as np
import pytest
import torch

import uipsf
from uipsf.model.fourpi import FourPiModel, swapped
from uipsf.model.fourpi_start import rough_start
from uipsf.params import Params
from uipsf.simulate import simulate

E, C, M, J, R = 6, 4, 3, 9, 13
#: the real beads' model: Zernikes to n = 6 and a free photon count per observation, as v1 (docs/4pi.md §8)
N_MAX_REAL = 6
STEPS = [0.0, -2.1, -4.0]                # the mirrors' phase steps from the first, as v1 found them


def _optics():
    return uipsf.Optics(NA=1.35, wavelength_nm=600, n_imm=1.406, n_med=1.406, pixel_size_nm=(129, 129))


@pytest.fixture(scope="module")
def grid():
    return uipsf.PupilGrid.build(_optics(), 64, device="cpu")


def _truth(model):
    up = model.pupils[0]
    rng = np.random.default_rng(1)
    ph_up, ph_lo = torch.zeros(len(up.phase_modes)), torch.zeros(len(up.phase_modes))
    for j, a, b in ((6, 0.4, -0.45), (8, 0.1, 0.0), (7, 0.0, -0.08), (11, 0.0, 0.1)):
        ph_up[up.phase_modes.index(j)], ph_lo[up.phase_modes.index(j)] = a, b
    return {"pupil.phase": ph_up, "lo.pupil.phase": ph_lo, "psf.sigma": torch.tensor([50.0, 50.0]),
            "fourpi.offset": torch.tensor([20.0, -15.0, 60.0]), "fourpi.steps": torch.tensor(STEPS[1:]),
            "fourpi.delta": torch.tensor([1.7, 3.0, 4.6]), "fourpi.share": torch.tensor([0.26, 0.24, 0.25]),
            "fourpi.balance": torch.tensor([0.5, 0.45, 0.55, 0.5]),
            "fourpi.coherence": torch.tensor([0.8, 0.75, 0.82, 0.7]),
            "emitter.xyz": torch.tensor(np.c_[rng.uniform(-60, 60, (E, 2)), rng.uniform(-100, 100, E)],
                                        dtype=torch.float32),
            "emitter.phase": torch.tensor(rng.uniform(-math.pi, math.pi, E), dtype=torch.float32),
            "emitter.photons": torch.full((E,), 8000.0), "emitter.background": torch.full((E, C), 10.0)}


def _bead_stacks(grid, slices=J):
    model = FourPiModel(grid, (R, R), n_max=4, magnitude_n_max=0, kind="scalar")
    z = -np.arange(-(slices // 2), slices // 2 + 1) * 100.0 * (J - 1) / max(slices - 1, 1)
    roi_xy = np.random.default_rng(0).uniform(20, 180, (E, 1, 2)).repeat(C, 1)
    batch = uipsf.Batch(data=torch.zeros(E, C, len(z) * M, R, R),
                        z_nm=torch.tensor(np.repeat(z, M), dtype=torch.float32),
                        roi_xy=torch.tensor(roi_xy, dtype=torch.float32))
    truth = _truth(model)
    start = {"xyz": truth["emitter.xyz"], "photons": truth["emitter.photons"],
             "background": truth["emitter.background"]}
    p = Params(model.specs(batch, start), E, values=truth)
    return model, simulate(model, p, batch, seed=2), {k: v for k, v in p.physical().items()}


@pytest.fixture(scope="module")
def beads(grid):
    """Six simulated 4Pi bead stacks: astigmatism of opposite sign in the two objectives (as v1 found), a
    little coma and spherical, misaligned arms, unequal channels; 9 slices 100 nm apart × 3 mirror steps."""
    return _bead_stacks(grid)


@pytest.fixture(scope="module")
def short_beads(grid):
    """The same beads in 3 slices over the same 800 nm: a Jacobian compared column by column needs every
    parameter's effect, not the stack's sampling, and the JVPs' reference costs a model per slice."""
    return _bead_stacks(grid, slices=3)


def test_an_objectives_apodisation_is_its_rotationally_symmetric_magnitude_modes(grid):
    """A 4Pi model is vectorial unless asked, and learns the magnitude in these alone (docs/4pi.md §20); the
    scalar model keeps every mode."""
    from uipsf.optics.zernike import symmetric_modes
    assert symmetric_modes(6) == [4, 11, 22]
    model = FourPiModel(grid, (R, R), n_max=6)
    assert model.kind == "vector"
    assert all(pu.magnitude_modes == [4, 11, 22] for pu in model.pupils)
    assert all(pu.truncated(4).magnitude_modes == [4, 11] for pu in model.pupils)
    assert len(FourPiModel(grid, (R, R), n_max=6, kind="scalar").pupils[0].magnitude_modes) == 27


def test_swapping_the_arms_labels_leaves_every_image_unchanged(beads):
    model, batch, truth = beads
    with torch.no_grad():
        mu = model(truth, batch)
        other = model(swapped(model, truth), batch)
    assert torch.allclose(mu, other, rtol=1e-4, atol=1e-4 * float(mu.max()))
    assert not torch.allclose(swapped(model, truth)["pupil.phase"], truth["pupil.phase"])


def test_the_start_finds_the_channels_offsets_and_turns_reversed_steps_round(beads):
    """Told the mirror steps the other way round from how they enter the model's phase ([−2, 0, 2]), the
    start turns them round from the fringe's direction and finds the channels' offsets from the light."""
    model, batch, truth = beads
    told = FourPiModel(model.grid, (R, R), n_max=4, magnitude_n_max=0, steps_rad=[-2, 0, 2], kind="scalar")
    start = rough_start(batch, told)
    assert start["steps_flipped"]
    assert np.allclose(start["steps"].numpy(), [-2, -4])
    d = np.angle(np.exp(1j * (start["deltas"].numpy() - truth["fourpi.delta"].numpy())))
    assert np.max(np.abs(d)) < 0.15
    assert 230 < start["period_nm"] < 320


@pytest.mark.long
def test_a_4pi_bead_fit_recovers_both_pupils_the_misalignment_the_phases_and_the_steps(beads):
    from uipsf.workflows.fourpi import learn_fourpi
    model, batch, truth = beads
    fresh = FourPiModel(model.grid, (R, R), n_max=4, magnitude_n_max=0, steps_rad=[2, 0, -2], kind="scalar")
    fit = learn_fourpi(fresh, batch, first_order=None)
    got, std = fit.shared(), fit.result.std
    # the arms' labels are a gauge: compare with the truth or its swap, whichever the fit took
    candidates = [truth, swapped(model, truth)]
    want = min(candidates, key=lambda t: float((t["pupil.phase"] - got["pupil.phase"]).abs().sum()))
    for name in ("pupil.phase", "lo.pupil.phase", "psf.sigma", "fourpi.offset", "fourpi.steps", "fourpi.delta",
                 "fourpi.share", "fourpi.balance", "fourpi.coherence"):
        d = got[name] - want[name]
        if name in ("fourpi.steps", "fourpi.delta"):
            d = torch.atan2(torch.sin(d), torch.cos(d))
        assert torch.all(d.abs() < 4 * std[name] + 1e-3), (name, got[name], want[name], std[name])
    ph = fit.result.params.physical()
    d = np.angle(np.exp(1j * (ph["emitter.phase"] - truth["emitter.phase"]).numpy()))
    assert np.all(np.abs(d) < 4 * std["emitter.phase"].numpy())
    assert torch.all((ph["emitter.xyz"] - truth["emitter.xyz"]).abs() < 4 * std["emitter.xyz"])


@pytest.fixture(scope="module")
def exported(beads):
    pytest.importorskip("smappy")
    from uipsf.workflows.fourpi import calibration
    model, _, truth = beads
    shared = {k: v for k, v in truth.items() if not k.startswith("emitter.")}
    return model, shared, calibration((model, shared), z_range_nm=500, dz_nm=20, roi_px=17)


def test_the_export_is_the_models_own_image_at_every_phase(beads):
    """I + Re(Q e^{iφ}) from three phases is the model's image at any other phase, exactly."""
    from uipsf.workflows.fourpi import sample_iab
    model, _, truth = beads
    shared = {k: v for k, v in truth.items() if not k.startswith("emitter.")}
    z = np.array([-300.0, 0.0, 170.0])
    I, Q = sample_iab(model, shared, z)
    for phi in (0.4, 2.5, -1.9):
        with torch.no_grad():
            image = model.channel_images(shared, torch.tensor(np.c_[np.zeros((3, 2)), z], dtype=torch.float32),
                                         torch.full((3,), phi)).double().numpy()
        assert np.allclose(I + np.real(Q * np.exp(1j * phi)), image, atol=1e-6 * image.max())


def test_the_fringe_period_comes_from_the_models_own_phase_and_the_fitter_follows_it(beads, exported):
    """Spots drawn from the learned model, fitted by SMAPpy's 4Pi fitter with the exported calibration:
    z comes back, and the fitted phase moves with z by the period the export measured, not a typed one."""
    from smappy.psf import Global4PiPSF
    model, shared, cal = exported
    assert cal.phase_per_nm < 0 and 230 < cal.period_nm < 320
    n, roi = 41, 13
    z = np.linspace(-300, 300, n)
    cavity = 0.7
    xyz = torch.tensor(np.c_[np.zeros((n, 2)), z], dtype=torch.float32)
    with torch.no_grad():
        # the bead's phase is the cavity's: the fitter's phase is k z + that, k the export's
        images = model.channel_images(shared, xyz, torch.full((n,), cavity)).double().numpy()
    o = (images.shape[-1] - roi) // 2
    spots = 20000 * np.moveaxis(images[..., o:o + roi, o:o + roi], 0, 1) + 5.0
    fit = Global4PiPSF(cal)
    v = fit.unpack(fit.fit(spots.astype(np.float32)))
    assert np.max(np.abs(v["z_nm"] - z)) < 5
    slope = np.polyfit(z, np.unwrap(v["phase_rad"]), 1)[0]
    assert slope == pytest.approx(cal.phase_per_nm, rel=0.01)
    offset = np.angle(np.exp(1j * (v["phase_rad"] - cal.phase_per_nm * z - cavity)))
    assert np.max(np.abs(offset)) < 0.05


# ---------------------------------------------------------------- the example beads (zenodo 10823308)

def _data():
    import os
    from pathlib import Path
    root = Path(os.environ.get("UIPSF_DATA", Path.home() / ".cache/uipsf/zenodo"))
    if not (root / "4pi_40nm_bead").is_dir():
        pytest.skip("the 4Pi example beads are not downloaded (scripts/uipsf/fetch_zenodo.py 4pi_40nm_bead/)")
    return root


def test_the_4pi_scans_are_cut_into_one_roi_per_channel_on_the_same_bead():
    pytest.importorskip("smappy")
    from smappy.calibrate.fourpi_beads import find_beads
    paths = sorted((_data() / "4pi_40nm_bead").glob("*/*.mat"))[:2]
    beads = find_beads(paths, conversion=0.44, offset=100, roi_size=21)
    E, C, J, M, Y, X = beads.data.shape
    assert (C, J, M, Y, X) == (4, 21, 3, 21, 21) and E >= 4
    # 50 nm steps (the stage's first reading repeated is not a step), z rising with the sample (docs/4pi.md §38)
    assert np.allclose(np.diff(beads.z_nm), 50, atol=1.5) and beads.z_nm[10] == 0
    # the quadrants are registered to a pixel or two, and each channel's ROI is on its bead
    assert np.max(np.abs(beads.roi_xy - beads.roi_xy[:, :1])) <= 2
    light = beads.data.sum((2, 3))                                            # (E, C, Y, X)
    light = np.clip(light - np.median(light, axis=(-2, -1), keepdims=True), 0, None)
    centre = [(light * g).sum((-2, -1)) / light.sum((-2, -1)) for g in np.mgrid[:Y, :X]]
    assert np.all(np.abs(np.array(centre) - 10) < 1.5)


def _tracks(cal, data, crop=15, step_nm=50.0):
    """Each bead and mirror step fitted slice by slice with SMAPpy's 4Pi fitter: the scatter of the phase
    (rad) and of z (nm) about a line through the stage, over the middle 15 slices, the median of both."""
    from smappy.psf import Global4PiPSF
    C, E, M, J, Y, X = data.shape
    o = (Y - crop) // 2
    rois = np.moveaxis(data[..., o:o + crop, o:o + crop], 0, 3).reshape(-1, C, crop, crop)
    fit = Global4PiPSF(cal)
    v = fit.unpack(fit.fit(rois.astype(np.float32)))
    phase, z = v["phase_rad"].reshape(E, M, J), v["z_nm"].reshape(E, M, J)
    stage = np.arange(J) * step_nm
    core = slice(3, J - 3)

    def scatter(u):
        return np.sqrt(np.mean((u - np.polyval(np.polyfit(stage[core], u, 1), stage[core])) ** 2))
    return (np.median([scatter(np.unwrap(phase[e, m, core])) for e in range(E) for m in range(M)]),
            np.median([scatter(z[e, m, core]) for e in range(E) for m in range(M)]),
            np.median(np.angle(np.exp(1j * (phase[:, 1:] - phase[:, :1]))), axis=(0, 2)))


def _light(monkeypatch, objectives):
    """`learn_fourpi` with a solver that only says ``objectives``, one per call, and where it started."""
    from types import SimpleNamespace

    import uipsf.workflows.fourpi as workflow
    asked, left = [], list(objectives)

    class Solver:
        def solve(self, problem, params, progress=None, cancel=None):
            asked.append(params.physical()["fourpi.offset"].tolist())
            return SimpleNamespace(params=params, history=[{"objective": left.pop(0)}], stop_reason="f")
    monkeypatch.setattr(workflow, "_loosened", lambda solver: solver)
    monkeypatch.setattr(workflow, "best_phases", lambda model, batch, params, noise: params)
    return workflow.learn_fourpi, Solver(), asked


def test_a_4pi_learning_keeps_the_better_of_two_opposite_misalignments(beads, monkeypatch):
    """Both are learnt to the end though the first looked better after its first stage: that stage does not tell
    which will win (docs/4pi.md §38)."""
    model, batch, _ = beads
    model = FourPiModel(model.grid, (R, R), n_max=4, magnitude_n_max=0, steps_rad=[2, 0, -2], kind="scalar")
    learn, solver, asked = _light(monkeypatch, [100.0, 110.0, 60.0, 50.0])
    fit = learn(model, batch, solver=solver)
    assert np.allclose(asked, [[60, 0, 0], [-60, 0, 0]] * 2)
    assert fit.result.history[-1]["objective"] == 50.0 and fit.first.history[-1]["objective"] == 110.0
    assert [(s["first"], s["objective"]) for s in fit.starts] == [(100.0, 60.0), (110.0, 50.0)]


def test_a_second_start_in_the_firsts_optimum_is_not_learnt_twice(beads, monkeypatch):
    """Misalignments opposite and objectives alike are one optimum under the arms' two labellings."""
    model, batch, _ = beads
    model = FourPiModel(model.grid, (R, R), n_max=4, magnitude_n_max=0, steps_rad=[2, 0, -2], kind="scalar")
    learn, solver, asked = _light(monkeypatch, [1e6, 1e6 + 5, 9e5])
    fit = learn(model, batch, solver=solver)
    assert len(asked) == 3 and fit.starts[1]["objective"] is None


@pytest.mark.slow
def test_a_4pi_learning_with_z_negated_gives_the_same_fit_mirrored(beads):
    """Negating z exchanges the pupils and is the same model otherwise (docs/4pi.md §38), so the learning must end
    at the same objective, with the pupils exchanged (or their labels swapped back) --
    not in another optimum, as it did from one start."""
    from dataclasses import replace

    from uipsf.solve import GaussNewtonLBFGS
    from uipsf.workflows.fourpi import learn_fourpi
    model, batch, _ = beads
    model = FourPiModel(model.grid, (R, R), n_max=4, magnitude_n_max=0, steps_rad=[2, 0, -2], kind="scalar")
    few = GaussNewtonLBFGS(max_iter=12)
    up = learn_fourpi(model, batch, solver=few)
    down = learn_fourpi(model, replace(batch, z_nm=-batch.z_nm), solver=few)
    a, b = up.result.history[-1]["objective"], down.result.history[-1]["objective"]
    assert abs(a - b) < 2e-4 * abs(a)
    got, b = up.shared(), down.shared()
    mirrored = {**b, "pupil.phase": b["lo.pupil.phase"], "lo.pupil.phase": b["pupil.phase"]}
    assert min(max(float((got[n] - want[n]).abs().max()) for n in ("pupil.phase", "lo.pupil.phase"))
               for want in (mirrored, swapped(model, mirrored))) < 0.03        # the arms' labels are a gauge


@pytest.mark.long
def test_the_learned_model_measures_v1s_beads_as_straight_as_v1s_model():
    """uiPSF v1's 18 training beads (its own ROIs, so both models see the same pixels), learnt here and
    fitted back by SMAPpy's 4Pi fitter with each model: the phase and z follow the stage as closely with
    this model as with v1's, to 10 % (measured: 7 % more phase scatter, 5 % more z; docs/4pi.md §8), and
    the mirror steps come out as v1's do.  Its period is measured from the model, not typed in."""
    pytest.importorskip("smappy")
    import h5py
    from smappy import fourpi

    from uipsf.model import PerObservation
    from uipsf.workflows.fourpi import calibration, learn_fourpi
    v1_path = _data() / "results/4pi_40nm_bead/psfmodel_zernike_4pi.h5"
    if not v1_path.exists():
        pytest.skip("v1's 4Pi bead model is not downloaded (results/4pi_40nm_bead/)")
    with h5py.File(v1_path, "r") as f:
        data, cor = f["rois/psf_data"][...], f["rois/cor"][...]        # (C, bead, step, slice, y, x)
    C, Eb, Mb, Jb, Y, X = data.shape
    z = -(np.arange(Jb) - (Jb - 1) / 2) * 50.0
    batch = uipsf.Batch(data=torch.as_tensor(np.transpose(data, (1, 0, 3, 2, 4, 5)).reshape(Eb, C, Jb * Mb, Y, X)),
                        z_nm=torch.as_tensor(np.repeat(z, Mb), dtype=torch.float32), s=1.0,
                        roi_xy=torch.as_tensor(np.transpose(cor, (1, 0, 2))[..., ::-1].astype(np.float32).copy()))
    grid = uipsf.PupilGrid.build(_optics(), 64)
    model = FourPiModel(grid, (Y, X), n_max=N_MAX_REAL, steps_rad=[2, 0, -2], intensity=PerObservation(),
                        kind="scalar")
    fit = learn_fourpi(model, batch)
    cal = calibration(fit, z_range_nm=600, dz_nm=25, roi_px=21)
    assert 255 < cal.period_nm < 280
    phase, z_rms, steps = _tracks(cal, data)
    phase_v1, z_rms_v1, steps_v1 = _tracks(fourpi.load_uipsf_v1(v1_path, transpose=False), data)
    assert phase <= 1.1 * phase_v1
    assert z_rms <= 1.1 * z_rms_v1
    assert np.allclose(steps, steps_v1, atol=0.03)


# ---------------------------------------------------------------------------------------------- vectorial (M7)

def _parts(grid, plates, polarisation="s", z=(0.0, 400.0), kind="vector"):
    """[4, K, Y, X] of an aberration-free emitter on the axis at heights ``z``: |h_up|², |h_lo|², Re and Im
    of the cross term, in one polarisation."""
    model = FourPiModel(grid, (R, R), n_max=4, magnitude_n_max=0, kind=kind, plates=plates)
    up, lo = model.pupils
    p = {"pupil.phase": torch.zeros(len(up.phase_modes)), "lo.pupil.phase": torch.zeros(len(lo.phase_modes)),
         "pupil.magnitude": torch.zeros(len(up.magnitude_modes)),
         "lo.pupil.magnitude": torch.zeros(len(lo.magnitude_modes)),
         "psf.sigma": torch.tensor([1e-3, 1e-3]), "fourpi.offset": torch.zeros(3)}
    zz = torch.tensor(z)
    xyz = torch.stack([torch.zeros_like(zz), torch.zeros_like(zz), zz], -1)[None]
    with torch.no_grad():
        return model.images(p, xyz, polarisation=polarisation)[0]


def _visibility(parts):
    """Per height: the photon-weighted mean of each pixel's |cross| / mean of the arms' light."""
    incoherent = 0.5 * (parts[0] + parts[1])
    return (torch.complex(parts[2], parts[3]).abs().sum((-2, -1)) / incoherent.sum((-2, -1))).numpy()


def test_plates_crossed_leave_a_freely_rotating_emitter_almost_no_interference(grid):
    """Behind plates at +45° and −45° each arm sends the other circular component into a channel: on the
    axis the in-plane dipoles' fields no longer meet, and only the rings interfere."""
    parts = _parts(grid, "crossed")
    c = R // 2
    assert float(torch.complex(parts[2], parts[3])[0, c, c].abs()) < 1e-3 * float(parts[0][0, c, c])
    assert _visibility(parts).max() < 0.35


def test_aligned_plates_interfere_fully_on_the_axis_and_least_at_focus(grid):
    """The axial dipole's field is reversed in the lower arm: where its ring overlaps the in-plane
    dipoles' spot, at focus, the cross terms cancel, and the modulation is lowest; the scalar model
    interferes fully everywhere."""
    parts = _parts(grid, "aligned")
    c = R // 2
    on_axis = torch.complex(parts[2], parts[3])[:, c, c].abs() / (0.5 * (parts[0] + parts[1]))[:, c, c]
    assert np.allclose(on_axis.numpy(), 1.0, atol=1e-3)
    focus, away = _visibility(parts)
    assert 0.5 < focus < 0.7 and away > focus + 0.15
    assert np.allclose(_visibility(_parts(grid, "aligned", kind="scalar")), 1.0, atol=1e-3)


def test_s_and_p_see_one_image_and_each_carries_the_emitters_light(grid):
    """The plates turn s and p into the two circular components, which for a freely rotating emitter
    give the same image; each counts as the whole of a channel's light, as the scalar model's does."""
    s, p = _parts(grid, "aligned", "s"), _parts(grid, "aligned", "p")
    # each is the other mirrored, and a round image is its own mirror: up to the pupil grid's sampling,
    # 0.14 % of the peak at 400 nm
    for k in (0, 2):
        assert float((s[k] - p[k]).abs().max()) < 0.005 * float(s[0].max())
    scalar = _parts(grid, "aligned", kind="scalar")
    assert float(s[0].sum()) == pytest.approx(float(scalar[0].sum()), rel=0.02)


def test_the_vectorial_model_is_differentiable_in_its_pupils(beads):
    """The vectorial model through a forward pass on the beads' batch: finite images, and a gradient for
    both objectives' pupils."""
    model, batch, truth = beads
    vector = FourPiModel(model.grid, (R, R), n_max=4, magnitude_n_max=0, kind="vector")
    p = {k: torch.as_tensor(v).clone().requires_grad_(k in ("pupil.phase", "lo.pupil.phase"))
         for k, v in truth.items()}
    mu = vector(p, batch)
    assert mu.shape == batch.data.shape and torch.isfinite(mu).all()
    mu.sum().backward()
    assert p["pupil.phase"].grad.abs().sum() > 0 and p["lo.pupil.phase"].grad.abs().sum() > 0


def test_a_beads_blur_in_z_is_the_same_whatever_the_mirror_steps(grid):
    """The bead kernel works along the slices: a stack with three mirror steps per slice is blurred as the
    same slices with one, not as if they were three times closer."""
    J3 = 9
    z = -np.arange(-(J3 // 2), J3 // 2 + 1) * 50.0
    roi_xy = torch.zeros(1, C, 2)
    out = {}
    for steps in (1, 3):
        model = FourPiModel(grid, (R, R), n_phases=steps, n_max=4, magnitude_n_max=0, bead_radius_nm=50.0,
                            steps_rad=[0.0, 2.0, -2.0][:steps], kind="scalar")
        batch = uipsf.Batch(data=torch.zeros(1, C, J3 * steps, R, R),
                            z_nm=torch.tensor(np.repeat(z, steps), dtype=torch.float32), roi_xy=roi_xy)
        start = {"xyz": torch.zeros(1, 3), "photons": torch.full((1,), 1000.0), "background": torch.zeros(1, C)}
        params = Params(model.specs(batch, start), 1)
        values = params.physical()
        values["fourpi.coherence"] = torch.ones(C)
        with torch.no_grad():
            out[steps] = model(values, batch)[0, :, ::steps]          # each slice's first mirror step
    assert torch.allclose(out[1], out[3], rtol=1e-4, atol=1e-4 * float(out[1].max()))


def test_a_model_learnt_with_the_beads_size_is_exported_for_a_point(grid):
    """The export draws a point emitter: a model with a bead kernel exports, and as the same model
    without one -- the bead's size is the beads', not the molecules'."""
    from uipsf.workflows.fourpi import sample_iab
    z = np.array([-200.0, 0.0, 200.0])
    out = {}
    for radius in (0.0, 20.0):
        model = FourPiModel(grid, (R, R), n_max=4, magnitude_n_max=0, bead_radius_nm=radius, kind="scalar")
        batch = uipsf.Batch(data=torch.zeros(1, C, 9 * M, R, R), z_nm=torch.zeros(9 * M), roi_xy=torch.zeros(1, C, 2))
        start = {"xyz": torch.zeros(1, 3), "photons": torch.ones(1), "background": torch.zeros(1, C)}
        shared = {k: v for k, v in Params(model.specs(batch, start), 1).physical().items()
                  if not k.startswith("emitter.")}
        out[radius] = sample_iab(model, shared, z)
    assert np.allclose(out[0.0][0], out[20.0][0]) and np.allclose(out[0.0][1], out[20.0][1])


@pytest.mark.parametrize("kind, radius, per_observation", [("scalar", 0.0, False), ("vector", 0.0, True),
                                                           ("scalar", 30.0, True),
                                                           pytest.param("vector", 30.0, False, marks=pytest.mark.slow)])
def test_the_linearised_jacobian_is_the_jvps_one(short_beads, kind, radius, per_observation):
    """The Jacobian the solver builds from the 4Pi model's linearisations (both pupils' columns by one DFT
    per channel, the emitter's, shares, channel offsets and maps from four PSF tangents) equals the one
    from JVPs through the whole model, scalar and vectorial, with and without a bead kernel."""
    from uipsf.model import PerObservation
    from uipsf.noise import ShiftedPoisson
    from uipsf.solve.problem import Problem
    _, batch, truth = short_beads
    model = FourPiModel(short_beads[0].grid, (R, R), n_max=4, magnitude_n_max=2, kind=kind, bead_radius_nm=radius,
                        intensity=PerObservation() if per_observation else None)
    start = {"xyz": truth["emitter.xyz"], "photons": truth["emitter.photons"],
             "background": truth["emitter.background"]}
    values = dict(truth)
    if per_observation:
        values.pop("emitter.photons")
        slices = batch.data.shape[2]
        values["emitter.photons_per_slice"] = truth["emitter.photons"][:, None] * torch.linspace(0.8, 1.2, slices)
    specs = model.specs(batch, start)
    shape = next(s.shape for s in specs if s.name == "pupil.magnitude")
    values["pupil.magnitude"] = torch.linspace(-0.03, 0.05, shape[0])          # a magnitude to differentiate
    values["lo.pupil.magnitude"] = -values["pupil.magnitude"]
    p = Params(specs, E, values=values)
    sub = batch.subset(slice(0, 1))
    pc = p.subset(slice(0, 1))
    fast = Problem(model, ShiftedPoisson(), sub, tangents=4)._jacobians(pc, sub)
    slow = Problem(model, ShiftedPoisson(), sub, tangents=4, linearise=False)._jacobians(pc, sub)
    for a, b in zip(fast, slow, strict=True):
        scale = b.abs().flatten(1).amax(1).clamp_min(1e-12)[:, None, None] if b.dim() == 3 else b.abs().max()
        assert float(((a - b).abs() / scale).max()) < 2e-3


@pytest.mark.parametrize("kind", ["scalar", "vector"])
def test_a_magnitude_both_objectives_share_is_one_parameter_and_its_jacobian_sums_both_arms(short_beads, kind):
    """``same_magnitude``: no ``lo.pupil.magnitude``, the lower pupil reading the upper's, and the solver's
    linearised column for it -- the sum of what it does through each objective -- the JVP's."""
    from uipsf.model.fourpi import lower_view
    from uipsf.noise import ShiftedPoisson
    from uipsf.solve.problem import Problem
    _, batch, truth = short_beads
    model = FourPiModel(short_beads[0].grid, (R, R), n_max=4, magnitude_n_max=2, kind=kind, same_magnitude=True)
    start = {"xyz": truth["emitter.xyz"], "photons": truth["emitter.photons"],
             "background": truth["emitter.background"]}
    specs = model.specs(batch, start)
    names = {s.name for s in specs}
    assert "pupil.magnitude" in names and "lo.pupil.magnitude" not in names and "lo.pupil.phase" in names
    values = {k: v for k, v in truth.items() if k != "lo.pupil.magnitude"}
    shape = next(s.shape for s in specs if s.name == "pupil.magnitude")
    values["pupil.magnitude"] = torch.linspace(-0.03, 0.05, shape[0])
    p = Params(specs, E, values=values)
    assert torch.equal(lower_view(p.physical())["pupil.magnitude"], p.physical()["pupil.magnitude"])
    sub, pc = batch.subset(slice(0, 1)), p.subset(slice(0, 1))
    fast = Problem(model, ShiftedPoisson(), sub, tangents=4)._jacobians(pc, sub)
    slow = Problem(model, ShiftedPoisson(), sub, tangents=4, linearise=False)._jacobians(pc, sub)
    for a, b in zip(fast, slow, strict=True):
        scale = b.abs().flatten(1).amax(1).clamp_min(1e-12)[:, None, None] if b.dim() == 3 else b.abs().max()
        assert float(((a - b).abs() / scale).max()) < 2e-3


def _minimal_model(grid, same_magnitude=True, learn_na=False, n_med=None, **kw):
    """A 4Pi model of two minimal pupils (`model.build.make_pupil`), on the grid a minimal pupil needs; ``n_med``
    the sample's typed index if not the grid's."""
    import dataclasses
    from types import SimpleNamespace

    from uipsf.model import make_pupil, pupil_grid
    spec = SimpleNamespace(order=4, magnitude="minimal", saf_damping=True, learn_na=learn_na)
    optics = grid.optics if n_med is None else dataclasses.replace(grid.optics, n_med=n_med)
    g = pupil_grid(optics, spec, size=64, device="cpu")
    pupils = [make_pupil(optics, spec, grid=g) for _ in range(2)]
    return FourPiModel(g, (R, R), n_max=4, pupils=pupils, same_magnitude=same_magnitude, **kw)


# the fast tier keeps one case of each property -- shared γ and NA, separate ones, scalar -- the rest are slow
@pytest.mark.parametrize("kind, same, na, n_med", [pytest.param("vector", True, False, None, marks=pytest.mark.slow),
                                                    pytest.param("vector", False, False, None, marks=pytest.mark.slow),
                                                    ("scalar", True, False, None), ("vector", True, True, None),
                                                    ("vector", False, True, None),
                                                    pytest.param("vector", True, False, 1.406, marks=pytest.mark.slow),
                                                    pytest.param("vector", True, False, 1.33, marks=pytest.mark.slow),
                                                    pytest.param("scalar", False, True, 1.33, marks=pytest.mark.slow)])
def test_minimal_pupils_share_one_gamma_and_their_linearised_jacobian_is_the_jvps(short_beads, kind, same, na, n_med):
    """Minimal pupils in a 4Pi model: one γ (and a learnt NA) for both objectives under ``same_magnitude``
    (`MAGNITUDE`), each its own otherwise; no ring when the sample is index-matched; the solver's linearised
    columns -- γ's the sum over both arms when shared -- equal the JVPs', with the pixel's blur under the learnt
    one.  ``n_med`` learns the buffer's index from that typed value, one for both objectives: from 1.33, below the
    NA, with the ring and its h."""
    from uipsf.noise import ShiftedPoisson
    from uipsf.solve.problem import Problem
    _, batch, truth = short_beads
    model = _minimal_model(short_beads[0].grid, same_magnitude=same, learn_na=na, kind=kind, pixel_blur=True,
                           round_sigma=True, n_med=n_med, learn_n_med=n_med is not None)
    start = {"xyz": truth["emitter.xyz"], "photons": truth["emitter.photons"],
             "background": truth["emitter.background"]}
    specs = model.specs(batch, start)
    names = {s.name for s in specs}
    assert "pupil.gamma" in names and ("lo.pupil.gamma" in names) != same
    ring = n_med is not None and n_med < 1.35
    assert ("pupil.ring_h" in names) == ring and ("lo.pupil.ring_h" in names) == (ring and not same)
    assert ("optics.n_med" in names) == (n_med is not None) and not any(n.startswith("lo.optics") for n in names)
    assert ("pupil.na" in names) == na and ("lo.pupil.na" in names) == (na and not same)
    values = {k: v for k, v in truth.items() if "magnitude" not in k}
    if na:
        values["pupil.na"] = torch.tensor(0.97 * model.pupils[0].na)
        if not same:
            values["lo.pupil.na"] = torch.tensor(0.95 * model.pupils[0].na)
    values["psf.sigma"] = torch.tensor([30.0])
    values["pupil.gamma"] = torch.tensor(0.3)
    if not same:
        values["lo.pupil.gamma"] = torch.tensor(0.2)
    if n_med is not None:
        values["optics.n_med"] = torch.tensor(n_med - 0.02)
    if ring:
        values["pupil.ring_h"] = torch.tensor(40.0)
        if not same:
            values["lo.pupil.ring_h"] = torch.tensor(80.0)
    p = Params(specs, E, values=values)
    sub, pc = batch.subset(slice(0, 1)), p.subset(slice(0, 1))
    fast = Problem(model, ShiftedPoisson(), sub, tangents=4)._jacobians(pc, sub)
    slow = Problem(model, ShiftedPoisson(), sub, tangents=4, linearise=False)._jacobians(pc, sub)
    for a, b in zip(fast, slow, strict=True):
        scale = b.abs().flatten(1).amax(1).clamp_min(1e-12)[:, None, None] if b.dim() == 3 else b.abs().max()
        assert float(((a - b).abs() / scale).max()) < 2e-3


@pytest.mark.long
def test_minimal_4pi_beads_give_back_their_gamma_sigma_pupils_and_phases(grid):
    """Simulated 4Pi bead stacks drawn with the form's model -- minimal pupils, one γ, σ round over the pixel's
    blur, vectorial -- learnt from the window's start (`learn_fourpi`): γ, σ, both pupils' phase, the misalignment
    and every bead's phase within 4 CRLB of the truth (or of its swap, the arms' labels being a gauge)."""
    from uipsf.workflows.fourpi import learn_fourpi
    truth_model = _minimal_model(grid, pixel_blur=True, round_sigma=True, steps_rad=[0.0] + STEPS[1:])
    z = -np.arange(-(J // 2), J // 2 + 1) * 100.0
    roi_xy = np.random.default_rng(0).uniform(20, 180, (E, 1, 2)).repeat(C, 1)
    batch = uipsf.Batch(data=torch.zeros(E, C, J * M, R, R), z_nm=torch.tensor(np.repeat(z, M), dtype=torch.float32),
                        roi_xy=torch.tensor(roi_xy, dtype=torch.float32))
    truth = {k: v for k, v in _truth(truth_model).items() if "magnitude" not in k}
    truth.update({"pupil.gamma": torch.tensor(0.35), "psf.sigma": torch.tensor([35.0])})
    start = {"xyz": truth["emitter.xyz"], "photons": truth["emitter.photons"],
             "background": truth["emitter.background"]}
    p = Params(truth_model.specs(batch, start), E, values=truth)
    data = simulate(truth_model, p, batch, seed=3)
    truth = p.physical()
    fresh = _minimal_model(grid, pixel_blur=True, round_sigma=True, steps_rad=[2, 0, -2])
    fit = learn_fourpi(fresh, data)
    got, std = fit.shared(), fit.result.std
    candidates = [truth, swapped(truth_model, truth)]
    want = min(candidates, key=lambda t: float((t["pupil.phase"] - got["pupil.phase"]).abs().sum()))
    for name in ("pupil.gamma", "psf.sigma", "pupil.phase", "lo.pupil.phase", "fourpi.offset", "fourpi.coherence"):
        d = got[name] - want[name]
        assert torch.all(d.abs() < 4 * std[name] + 1e-3), (name, got[name], want[name], std[name])
    d = np.angle(np.exp(1j * (fit.result.params.physical()["emitter.phase"] - want["emitter.phase"]).numpy()))
    assert np.all(np.abs(d) < 4 * std["emitter.phase"].numpy())


@pytest.mark.long
def test_4pi_beads_give_their_buffers_index_back_within_its_crlb(grid):
    """Simulated 4Pi bead stacks with the buffer at 1.37 behind objectives typed index-matched (1.406), learnt with
    *learn sample index* from the typed value: n_med within 3 CRLB of the truth, γ and σ beside it (docs/4pi.md
    §24)."""
    from uipsf.workflows.fourpi import learn_fourpi
    truth_model = _minimal_model(grid, pixel_blur=True, round_sigma=True, steps_rad=[0.0] + STEPS[1:],
                                 learn_n_med=True)
    z = -np.arange(-(J // 2), J // 2 + 1) * 100.0
    roi_xy = np.random.default_rng(0).uniform(20, 180, (E, 1, 2)).repeat(C, 1)
    batch = uipsf.Batch(data=torch.zeros(E, C, J * M, R, R), z_nm=torch.tensor(np.repeat(z, M), dtype=torch.float32),
                        roi_xy=torch.tensor(roi_xy, dtype=torch.float32))
    truth = {k: v for k, v in _truth(truth_model).items() if "magnitude" not in k}
    truth.update({"pupil.gamma": torch.tensor(0.35), "psf.sigma": torch.tensor([35.0]),
                  "optics.n_med": torch.tensor(1.37)})
    start = {"xyz": truth["emitter.xyz"], "photons": truth["emitter.photons"],
             "background": truth["emitter.background"]}
    p = Params(truth_model.specs(batch, start), E, values=truth)
    data = simulate(truth_model, p, batch, seed=3)
    fresh = _minimal_model(grid, pixel_blur=True, round_sigma=True, steps_rad=[2, 0, -2], learn_n_med=True)
    fit = learn_fourpi(fresh, data)
    got, std = fit.shared(), fit.result.std
    for name, want in (("optics.n_med", 1.37), ("pupil.gamma", 0.35), ("psf.sigma", 35.0)):
        assert abs(float(got[name].reshape(-1)[0]) - want) < 3 * float(std[name].reshape(-1)[0]) + 1e-3, (
            name, got[name], std[name])
    assert float(std["optics.n_med"]) < 0.02


def test_the_pixels_blur_is_under_the_learnt_one_in_both_arms(grid):
    """``pixel_blur``: the image with σ over the pixel's own blur is the image of their sum in quadrature without
    it -- the 4Pi model had taken the setting and blurred by σ alone."""
    batch = uipsf.Batch(data=torch.zeros(1, C, 3, R, R), z_nm=torch.zeros(3), roi_xy=torch.zeros(1, C, 2))
    start = {"xyz": torch.zeros(1, 3), "photons": torch.ones(1), "background": torch.zeros(1, C)}
    xyz = torch.tensor([[0.0, 0.0, -150.0], [10.0, 0.0, 0.0], [0.0, -20.0, 150.0]])
    images = []
    pixel = 129 / math.sqrt(12)
    for pixel_blur, sigma in ((True, 40.0), (False, math.hypot(40.0, pixel))):
        model = FourPiModel(grid, (R, R), n_phases=3, n_max=4, round_sigma=True, sigma_nm=(sigma, sigma),
                            pixel_blur=pixel_blur)
        values = Params(model.specs(batch, start), 1).physical()
        images.append(model.channel_images(values, xyz, torch.zeros(3)))
    assert torch.allclose(images[0], images[1], atol=1e-6 * float(images[1].max()))
