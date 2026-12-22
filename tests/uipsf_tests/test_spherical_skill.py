"""The spherical-alignment skill's script: the lines of a collar series, and the setting for an emitter's depth."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import uipsf
from uipsf.workflows import BeadSettings, PSFModelSettings, bead_model

SCRIPT = Path(__file__).parents[2] / ".claude" / "skills" / "spherical-alignment" / "spherical.py"


@pytest.fixture(scope="module")
def spherical():
    spec = importlib.util.spec_from_file_location("spherical_alignment", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def series(z11, slope=0.45, zero=18.0):
    return [{"nm": {"11": z, "22": zero + slope * z}} for z in z11]


def test_the_lines_of_a_series_give_back_the_slope_and_the_leftover(spherical):
    fitted = spherical.lines(series([-5.0, 20.0, 60.0]))
    assert fitted[22] == pytest.approx([0.45, 18.0])
    assert set(fitted) == {22}                                      # Z37 was not fitted, so it has no line
    assert spherical.on_line(40.0, fitted) == pytest.approx({11: 40.0, 22: 36.0})


def test_a_series_that_hardly_turned_the_collar_is_refused(spherical):
    with pytest.raises(SystemExit, match="turn the collar further"):
        spherical.lines(series([0.0, 4.0, 9.0]))


def test_the_best_setting_comes_with_the_range_that_is_as_good(spherical):
    z = np.linspace(-20.0, 80.0, 13)
    at, low, high = spherical.best(z, 1 - ((z - 26) / 100) ** 2)     # 1 % is lost 10 nm away
    assert at == pytest.approx(26, abs=0.2) and (low, high) == pytest.approx((16, 36), abs=0.3)


def test_a_deeper_emitter_wants_more_positive_z11_on_the_beads(spherical):
    from uipsf.diagnostics.figures import ring_balance
    optics = uipsf.Optics(NA=1.49, wavelength_nm=680, n_imm=1.518, n_med=1.333, pixel_size_nm=(105.0, 105.0))
    model = bead_model(optics, BeadSettings(psf=PSFModelSettings(zernike_order=6)), (13, 13), z_max_nm=1000,
                       device="cpu")
    astigmatic = torch.zeros(len(model.psf.pupil.phase_modes))
    astigmatic[list(model.psf.pupil.phase_modes).index(6)] = 1.0     # the measured pupil's, which is left out
    cal = SimpleNamespace(model=model, shared={
        "pupil.phase": astigmatic, "pupil.magnitude": torch.zeros(0), "pupil.gamma": torch.tensor(0.5),
        "pupil.ring_h": torch.tensor(50.0), "psf.sigma": torch.tensor([30.0])})
    fitted = spherical.lines(series([0.0, 20.0, 60.0]))              # a second spherical stays, as on a real microscope
    grid = np.linspace(-20.0, 80.0, 9)
    pupils = [spherical.with_phase(cal, spherical.on_line(z, fitted)) for z in grid]
    at = {d: spherical.best(grid, [spherical.emitter_peak(p, d) for p in pupils])[0] for d in (0.0, 300.0)}
    assert -5 < at[0.0] < 20 and at[300.0] > at[0.0] + 10
    balance = [ring_balance(spherical.with_phase(cal, spherical.on_line(at[d], fitted))) for d in (0.0, 300.0)]
    assert balance[1] < balance[0] - 0.1                             # the beads then show their ring above focus
