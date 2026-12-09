"""One bead scanned by a beam (`uipsf.workflows.scan_beads`, `uipsf.model.iris`): the iris's shadow, what the
user holds or leaves learnt (`ScanOptions.fixed`), the half-moon's offset across its step line, the vortex, and a
beam taken over from another scan's fit (`beam_of`)."""
import numpy as np
import pytest
import torch

from uipsf.workflows.scan_beads import (
    FIXABLE,
    ScanOptions,
    beam_of,
    canonical_ellipse,
    fit_best,
    fixed_coordinates,
    handedness_starts,
    modes_text,
    parse_modes,
    pattern_offset,
    retarder_row,
    simulate_scan,
)

#: a small, quick fit: an open detector, the iris a disc in a pupil plane, a coarse pupil grid
QUICK = dict(grid=32, iters=80, apd_um=0.0, iris_z_mm=0.0)
TRUTH = {"iris.na": 1.2, "iris.centre": [0.03, -0.02], "emitter.xyz": (20.0, -30.0, 100.0), "photons": 3e5,
         "background": 2.0, "mask.alpha": 1.0}


def _iris_pair(z_mm):
    from uipsf.model import MinimalPupil, minimal_grid_optics
    from uipsf.model.iris import FresnelIris, IrisPupil
    from uipsf.optics import Optics
    from uipsf.optics.grid import PupilGrid
    o = Optics(NA=1.45, wavelength_nm=640.0, n_imm=1.518, n_med=1.33, pixel_size_nm=(50.0, 50.0))
    grid = PupilGrid.build(minimal_grid_optics(o), 64, device="cpu", dtype=torch.float64)
    pupil = MinimalPupil(grid, phase_modes=[], na=1.45, held_gamma=0.0, held_ring_h=0.0, learn_na=False)
    f64 = dict(dtype=torch.float64)
    p = {"iris.na": torch.tensor(1.2, **f64), "iris.centre": torch.tensor([0.05, -0.03], **f64),
         **{spec.name: torch.zeros(spec.shape, **f64) for spec in pupil.specs()}}
    return IrisPupil(pupil)(p), FresnelIris(pupil, z_mm, 640.0, 1.8 / 4)(p)


def test_the_iris_shadow_right_at_the_slm_is_the_disc():
    (disc, _), (shadow, phase) = _iris_pair(1e-3)
    inside = disc > 0.999                  # off the edge, which each softens its own way
    assert float((shadow - disc)[inside].abs().max()) < 0.07
    assert float(shadow.sum() / disc.sum()) == pytest.approx(1.0, abs=0.02)
    assert float((shadow * (disc < 0.001)).max()) < 0.07
    assert float(phase[inside].abs().max()) < 0.05


def test_the_iris_shadow_45_mm_before_the_slm_has_fringes_and_a_phase():
    (disc, _), (shadow, phase) = _iris_pair(45.0)
    inside = disc > 0.9
    assert float(shadow[inside].std()) > 0.02                  # the Fresnel fringes
    assert float(phase[inside].abs().max()) > 0.05


def test_the_modes_read_back_as_written():
    assert modes_text(parse_modes("5-11,22")) == "5-11,22"
    assert parse_modes("5-8, 11") == (5, 6, 7, 8, 11)
    assert parse_modes("") == ()


def test_a_held_value_is_turned_into_the_fits_coordinate():
    held = fixed_coordinates({"na": 1.2, "iris_centre": [0.05, None], "mask_rotation_deg": 90.0,
                              "detector_offset_nm": [100.0, 0.0]}, [5, 6], 0.5, 1.5)
    assert held["iris_centre"] == [(0, 0.05)]                  # y left learnt
    assert held["m_rotation"][0][1] == pytest.approx(np.pi / 2)
    assert held["ph_off"] == [(0, 1.0), (1, 0.0)]              # in units of 100 nm
    na = 0.5 + 1.0 / (1 + np.exp(-held["na"][0][1]))
    assert na == pytest.approx(1.2)


def test_a_held_value_the_fit_has_no_name_for_is_refused():
    with pytest.raises(ValueError, match="cannot hold"):
        fixed_coordinates({"iris": 1.0}, [5], 0.5, 1.5)
    with pytest.raises(ValueError, match="phases held"):
        fixed_coordinates({"phase": [0.0]}, [5, 6], 0.5, 1.5)
    with pytest.raises(ValueError, match="outside"):
        fixed_coordinates({"na": 1.6}, [5], 0.5, 1.5)
    assert set(FIXABLE) >= {"na", "iris_centre", "mask_offset", "mask_alpha", "ellipticity_deg"}


@pytest.mark.slow
def test_a_y_half_moon_gives_back_its_rotation_and_its_offset_across_the_step_line():
    """A y donut's step line runs along y (90°): its offset is in x, which the old hold of the centre's x at 0
    would have pinned."""
    th = np.radians(92.0)
    options = ScanOptions(mask="half-moon", mask_rotation_deg=90.0, polarisation="linear", **QUICK)
    truth = dict(TRUTH, **{"mask.rotation": th, "mask.centre": [-0.06 * np.sin(th), 0.06 * np.cos(th)]})
    scan, _ = simulate_scan(options, truth, shape=(25, 25), step_nm=(50, 50))
    row = fit_best(scan, options).row
    assert np.degrees(row["mask_params"]["rotation"]) == pytest.approx(92.0, abs=1.0)
    assert row["mask_params"]["offset"] == pytest.approx(0.06, abs=0.005)
    n = np.array([-np.sin(th), np.cos(th)])
    value, sd = pattern_offset(row)
    assert value == pytest.approx(0.06 - n @ np.array([0.03, -0.02]), abs=0.006)
    assert 0 < sd < 0.01


@pytest.mark.slow
def test_a_vortex_gives_back_its_centre_and_a_held_value_stays_put():
    options = ScanOptions(mask="vortex", fixed={"ellipticity_deg": 45.0, "mask_alpha": 1.0}, **QUICK)
    truth = dict(TRUTH, **{"mask.centre": [0.05, -0.04], "beam.ellipticity": np.pi / 4})
    scan, _ = simulate_scan(options, truth, shape=(25, 25), step_nm=(50, 50))
    row = fit_best(scan, options).row
    assert row["mask_params"]["centre"] == pytest.approx([0.05, -0.04], abs=0.005)
    assert row["mask_params"]["alpha"] == 1.0
    assert row["ellipticity_deg"] == 45.0
    assert "m_alpha" not in row["std"]                          # held: no error of its own
    assert row["fixed"] == {"ellipticity_deg": 45.0, "mask_alpha": 1.0}


@pytest.mark.slow
def test_a_gaussian_scans_beam_held_in_a_top_hat_fit_leaves_only_the_pattern_to_learn():
    gauss = ScanOptions(**QUICK)
    truth = dict(TRUTH, **{"iris.na": 1.15})
    scan, _ = simulate_scan(gauss, truth, shape=(25, 25), step_nm=(50, 50), seed=1)
    beam = fit_best(scan, gauss).row
    same, fixed = beam_of(beam)
    assert same["modes"] == gauss.modes and same["fill"] == "gauss"
    assert fixed["na"] == beam["na"] and len(fixed["phase"]) == len(gauss.modes)
    top = ScanOptions(mask="top-hat", fixed=fixed, **QUICK)
    scan, _ = simulate_scan(top, dict(truth, **{"mask.centre": [0.04, 0.02], "mask.radius": 0.7}),
                            shape=(25, 25), step_nm=(50, 50), seed=2)
    row = fit_best(scan, top).row
    assert row["na"] == pytest.approx(beam["na"], abs=1e-4)
    assert row["iris_centre"] == pytest.approx(beam["iris_centre"], abs=1e-3)
    assert row["mask_params"]["centre"] == pytest.approx([0.04, 0.02], abs=0.01)
    assert row["mask_params"]["radius"] == pytest.approx(0.7, abs=0.01)
    assert not any(name.startswith(("iris_centre", "na", "astig")) for name in row["std"])


@pytest.mark.slow
def test_an_slm_that_reflects_its_two_halves_unalike_is_learnt_as_the_balance():
    options = ScanOptions(mask="half-moon", balance=True, polarisation="linear", **QUICK)
    truth = dict(TRUTH, **{"mask.centre": [0.0, 0.04], "mask.balance": 0.8})
    scan, _ = simulate_scan(options, truth, shape=(25, 25), step_nm=(50, 50))
    row = fit_best(scan, options).row
    assert row["mask_params"]["balance"] == pytest.approx(0.8, abs=0.02)


# ------------------------------------------------------------------------------------- a vortex retarder

def test_an_ellipse_is_said_with_its_ellipticity_within_45_degrees():
    """The fit's (ψ, χ) are unbounded: (−79.6, 60.1) is the ellipse (10.4, 29.9) up to a global phase."""
    assert canonical_ellipse(-79.6, 60.1) == (10.4, 29.9)
    assert canonical_ellipse(0.0, 135.0) == (0.0, -45.0)
    assert canonical_ellipse(200.0, 10.0) == (20.0, 10.0)
    assert canonical_ellipse(10.0, 45.0) == (10.0, 45.0)


def test_a_retardance_above_half_a_wave_is_said_as_the_plate_below_it_turned_by_90_degrees():
    p = {"retarder.rotation": torch.tensor(np.radians(20.0)), "retarder.retardance": torch.tensor(0.56),
         "retarder.centre": torch.tensor([0.01, 0.02])}
    row = retarder_row(ScanOptions(retarder=1), p)
    assert row == {"order": 1, "rotation_deg": 110.0, "retardance": 0.44, "centre": [0.01, 0.02], "hwp_after": False}


def test_a_retarder_with_a_learnt_ellipticity_is_fitted_from_either_handedness():
    assert handedness_starts(ScanOptions(retarder=1)) == (30.0, -30.0)
    assert handedness_starts(ScanOptions(retarder=1, fixed={"ellipticity_deg": 45.0})) == (None,)
    assert handedness_starts(ScanOptions(retarder=1, polarisation="linear")) == (None,)
    assert handedness_starts(ScanOptions()) == (None,)


def test_a_retarders_values_can_be_held():
    held = fixed_coordinates({"retarder_rotation_deg": 30.0, "retarder_retardance": 0.5,
                              "retarder_centre": [None, 0.02]}, [], 0.5, 1.5)
    assert held["r_rotation"] == [(0, pytest.approx(np.radians(30.0)))]
    assert held["r_retardance"] == [(0, pytest.approx(0.0))]
    assert held["r_centre"] == [(1, 0.02)]


RETARDER = dict(TRUTH, **{"retarder.centre": [0.05, -0.03], "retarder.retardance": 0.46})


@pytest.mark.slow
def test_a_vortex_retarder_with_linear_light_gives_back_its_rotation_retardance_and_centre():
    """Linear light at 10°, the plate at 50°: the converted light sees only 2δ − ψ, what a retardance off half a
    wave leaves unconverted ψ alone -- both learnt, the plate's rotation as 2δ − ψ (`fit_scan`)."""
    options = ScanOptions(retarder=1, polarisation="linear", **dict(QUICK, iters=300))
    truth = dict(RETARDER, **{"retarder.rotation": np.radians(50.0), "beam.angle": np.radians(10.0)})
    scan, _ = simulate_scan(options, truth, shape=(25, 25), step_nm=(50, 50))
    row = fit_best(scan, options).row
    r = row["retarder"]
    assert r["rotation_deg"] == pytest.approx(50.0, abs=2.5)
    assert row["angle_deg"] == pytest.approx(10.0, abs=2.5)
    assert r["retardance"] == pytest.approx(0.46, abs=0.01)
    assert r["centre"] == pytest.approx([0.05, -0.03], abs=0.003)
    assert row["azimuthal_share"] > 0.9


@pytest.mark.slow
def test_a_vortex_retarder_with_elliptical_light_finds_the_handedness():
    """From χ = 0 alone this fit ended in the other handedness's basin, 126 deviance above the truth."""
    options = ScanOptions(retarder=1, **dict(QUICK, iters=300))
    truth = dict(RETARDER, **{"retarder.rotation": np.radians(50.0), "beam.angle": np.radians(10.0),
                              "beam.ellipticity": np.radians(30.0)})
    scan, _ = simulate_scan(options, truth, shape=(25, 25), step_nm=(50, 50))
    row = fit_best(scan, options).row
    assert (row["angle_deg"], row["ellipticity_deg"]) == pytest.approx((10.0, 30.0), abs=2.0)
    assert row["retarder"]["rotation_deg"] == pytest.approx(50.0, abs=2.5)
    assert row["retarder"]["retardance"] == pytest.approx(0.46, abs=0.01)


@pytest.mark.slow
def test_circular_light_and_a_half_wave_plate_after_the_retarder_give_back_the_retardance_and_the_ellipse():
    """The setup whose zero is dark for any ellipse: what fills it is the light a retardance off half a wave
    leaves unconverted, and the fit says how much."""
    options = ScanOptions(retarder=1, retarder_hwp=True, **dict(QUICK, iters=300))
    truth = dict(RETARDER, **{"retarder.rotation": np.radians(50.0), "beam.angle": np.radians(10.0),
                              "beam.ellipticity": np.radians(35.0)})
    scan, psf = simulate_scan(options, truth, shape=(25, 25), step_nm=(50, 50))
    row = fit_best(scan, options).row
    assert row["ellipticity_deg"] == pytest.approx(35.0, abs=3.0)
    assert row["retarder"]["retardance"] == pytest.approx(0.46, abs=0.01)
    assert row["retarder"]["centre"] == pytest.approx([0.05, -0.03], abs=0.005)
    assert row["retarder"]["hwp_after"] and "azimuthal_share" not in row
    assert 0.0 < row["zero_fill"] < 0.1


def _modelled_tophat():
    """A top-hat scan's model at known parameters, without a fit (`model_for` on `simulate_scan`'s truth)."""
    from uipsf.workflows.scan_beads import model_for
    options = ScanOptions(mask="top-hat", **QUICK)
    truth = dict(TRUTH, **{"mask.centre": [0.04, 0.0], "mask.radius": 0.7})
    data, p = simulate_scan(options, truth, shape=(15, 15), step_nm=(60.0, 60.0))
    return model_for(data, options, p)


def test_a_scanned_beams_model_file_reads_back_and_builds_the_same_scan_and_focus(tmp_path):
    from uipsf.export.model_file import has_model, load_model
    from uipsf.export.scanned_model import is_scanned_model, load_scanned_model, save_scanned_model
    fit = _modelled_tophat()
    path = tmp_path / "beam.h5"
    save_scanned_model(fit, path, focus_grid=(21, 40.0, 11, 200.0))
    assert is_scanned_model(path) and not has_model(path)
    with pytest.raises(ValueError, match="load_scanned_model"):
        load_model(path)
    model = load_scanned_model(path)
    assert model.options.mask == "top-hat" and model.options.modes == fit.options.modes
    assert float(model.params["mask.radius"]) == pytest.approx(0.7)
    assert np.allclose(model.fit().mu, fit.mu, rtol=1e-12, atol=0)
    again = model.beam().intensity(model.params, (21, 21), (40.0, 40.0), model.focus["z_nm"]).numpy()
    assert np.allclose(again, model.focus["intensity"], rtol=1e-12)
    # the stored input field is the beam's own: a flat beam's unit power over the lit pupil, inside the iris
    Ex, Ey = model.field["Ex"], model.field["Ey"]
    u = model.field["pupil"]
    r = np.hypot(*np.meshgrid(u - 0.03, u + 0.02))         # about the iris's centre, objective pupil radii
    lit = np.abs(Ex) ** 2 + np.abs(Ey) ** 2
    assert lit[r > 1.2 / 1.45 + 0.1].max() < 1e-3 * lit.max()
    assert model.field["wavelength_nm"] == 640.0 and model.field["objective_na"] == 1.45


def test_the_hessians_errors_are_put_into_the_parameters_units():
    from uipsf.workflows.scan_beads import POS, physical_std
    p = {"emitter.xyz": torch.zeros(1, 3, dtype=torch.float64), "mask.radius": torch.tensor(0.59, dtype=torch.float64),
         "beam.fill": torch.tensor(2.0, dtype=torch.float64), "pupil.phase": torch.zeros(2, dtype=torch.float64),
         "iris.centre": torch.zeros(2, dtype=torch.float64)}
    row = {"std": {"xyz[2]": 0.5, "m_radius": 0.1, "lnfill": 0.05, "astig 0": 0.01, "iris_centre[1]": 0.002}}
    sd = physical_std(row, p, [5, 6])
    assert sd["emitter.xyz"][0, 2] == pytest.approx(0.5 * POS) and np.isnan(sd["emitter.xyz"][0, 0])
    assert float(sd["mask.radius"]) == pytest.approx(0.1 * 0.78 * 0.5 * 0.5)      # at the sigmoid's middle
    assert float(sd["beam.fill"]) == pytest.approx(0.1)
    assert np.isnan(sd["pupil.phase"][0]) and sd["pupil.phase"][1] == pytest.approx(0.01)
    assert sd["iris.centre"][1] == pytest.approx(0.002) and np.isnan(sd["iris.centre"][0])
