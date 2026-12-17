"""A PSF calibration learnt on a training host (`smappy.calibrate.remote`), with ssh played by a shell here.

The stand-in for ``ssh`` runs the host's command on this computer, so the worker, its messages and what travels
are real; the host is a process of its own that has none of the objects of this one.
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from smappy.calibrate import remote, wire
from smappy.training import jobs

import uipsf

ROOT = Path(__file__).parents[2]
posix = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in host is a POSIX shell")


# ------------------------------------------------------------------------------------------- the format

def test_a_message_gives_back_every_kind_of_value_a_learning_holds():
    grid = np.arange(6.0).reshape(2, 3)
    value = {"a": [1, 2.5, None, True, "µ"], 3: (np.float32(1.5), float("nan")), ("x", 1): {4, 5}, "grid": grid,
             "same": [grid], "f": np.asfortranarray(grid), "none": np.zeros((0, 3), bool), "s": np.array(["ab", "c"]),
             "o": np.array([None, "why", 2], object), "t": torch.arange(3, dtype=torch.float64),
             "c": torch.ones(2, dtype=torch.complex64) * 1j, "d": torch.float32, "cpu": torch.device("cpu")}
    back = wire.unpack(wire.pack(value), device="cpu")
    assert back["a"] == value["a"] and back[("x", 1)] == {4, 5} and back["o"].tolist() == [None, "why", 2]
    assert type(back[3][0]) is np.float32 and np.isnan(back[3][1]) and isinstance(back[3], tuple)
    assert back["same"][0] is back["grid"] and back["grid"].flags.writeable       # one object stays one
    assert np.array_equal(back["f"], grid) and back["none"].shape == (0, 3) and back["s"].tolist() == ["ab", "c"]
    assert torch.equal(back["t"], value["t"]) and torch.equal(back["c"], value["c"])
    assert back["d"] is torch.float32 and back["cpu"].type == "cpu"


def test_a_model_comes_back_the_same_model():
    from uipsf_tests.test_pupil_spline import _truth
    model, shared = _truth()
    shared["pupil.magnitude"] = torch.zeros(len(model.psf.pupil.magnitude_modes))
    again, values = wire.unpack(wire.pack((model, shared)), device="cpu")
    z = torch.tensor([[0.0, 0.0, -300.0], [40.0, -20.0, 200.0]])
    from uipsf.export import sample_psf
    cpu = {k: v.cpu() for k, v in shared.items()}
    one, two = (sample_psf(m, s, z, 15).cpu().numpy() for m, s in ((model, cpu), (again, values)))
    assert np.abs(one - two).max() < 1e-5 * one.max()


def test_only_the_rows_asked_for_travel_and_the_others_read_as_zero():
    data = np.random.default_rng(0).normal(size=(1000, 9, 9)).astype(np.float32)
    keep = np.arange(1000) % 10 == 0
    message = wire.pack(wire.Rows(data, keep))
    back = wire.unpack(message)
    assert len(message) < 0.11 * data.nbytes and back.shape == data.shape
    assert np.array_equal(back[keep], data[keep]) and not back[~keep].any()


def test_what_is_not_ours_is_neither_sent_nor_read():
    with pytest.raises(wire.WireError, match=r"it\['f'\] is a builtins.function"):
        wire.pack({"f": lambda: 0})
    with pytest.raises(wire.WireError, match="pathlib"):
        wire.pack(Path("/data/cells"))
    good = wire.pack(wire.Rows(np.zeros(2), np.ones(2, bool)))
    assert wire.unpack(good).shape == (2,)
    import json
    for module, name in (("subprocess", "Popen"), ("uipsf.noise", "torch.device"), ("uipsf.noise", "NoSuchThing"),
                         ("smappy.calibrate.psf_run", "Path")):
        text = json.dumps({"root": {"#": 0}, "nodes": [["object", module, name, []]]}).encode()
        with pytest.raises(wire.WireError):
            wire.unpack(wire.LENGTH.pack(len(text)) + text)


def test_a_model_made_without_a_gpu_is_sent_for_the_hosts():
    from uipsf_tests.test_pupil_spline import _truth
    model, _ = _truth()
    batch = uipsf.Batch(data=torch.zeros(1, 1, 1, 5, 5), z_nm=torch.zeros(1))
    back, data, fit = wire.unpack(wire.pack((model, batch, torch.zeros(3)), to_gpu=True), device="meta")
    assert back.psf.grid.rho.device.type == "meta"                       # "meta" stands in for a GPU
    assert data.data.device.type == "cpu" and fit.device.type == "cpu"


# ------------------------------------------------------------------------------------------- the host

@pytest.fixture
def box(tmp_path, monkeypatch):
    """A host whose ssh is a shell here, and what the shells were given."""
    started = []
    real = subprocess.Popen

    def popen(argv, **kwargs):
        if argv[0] != "ssh":                              # this computer's own (`vm_stat`)
            return real(argv, **kwargs)
        assert "BatchMode=yes" in argv and "ServerAliveInterval=15" in argv
        process = real(["bash", "-c", "exec " + argv[-1]], env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                       **kwargs)
        started.append(process)
        return process
    monkeypatch.setattr(subprocess, "Popen", popen)

    def host(command=f"{sys.executable} -m decode_smlm.cli", **kwargs):
        jobs.set_hosts([jobs.Host("box", "box.example", command=command, **kwargs)])
        return started
    yield host
    for process in started:
        assert process.poll() is not None                # no worker outlives its run


def _truth_batch(n=4):
    """Beads of a known model, small, and the optics and settings to learn them with."""
    from smappy.calibrate.pupil import BeadSettings, PSFModelSettings

    from uipsf_tests.test_pupil_spline import ROI, _draw, _truth
    model, shared = _truth()
    z = -(np.arange(13) * 100.0 - 600.0)
    rng = np.random.default_rng(0)
    data = np.stack([_draw(model, shared, np.c_[np.zeros((len(z), 2)), z + 20.0 * i], 30000) for i in range(n)])
    data = rng.poisson(data.reshape(n, 1, len(z), ROI, ROI) + 20.0)
    batch = uipsf.Batch(data=torch.tensor(data, dtype=torch.float32), z_nm=torch.tensor(-z, dtype=torch.float32))
    return batch, [model.psf.grid.optics], BeadSettings(psf=PSFModelSettings(zernike_order=2))


@posix
@pytest.mark.slow
def test_beads_learnt_on_a_host_give_the_model_learnt_here_and_start_the_next_run(box):
    box()
    batch, optics, settings = _truth_batch()
    here = remote.Learner()("calibrate_beads", batch, optics, settings)
    entries = []
    with remote.Learner("box") as learn:
        there = learn("calibrate_beads", batch, optics, settings, progress=entries.append,
                      cancel=threading.Event())
        assert learn.record["host"] == "box" and "warning" not in learn.record
        # the same connection again, from the last fit: what *Calibrate* with other marks does
        again = learn("calibrate_beads", batch, optics, settings, warm_start=there, decisions={0: "exclude"})
    assert remote.said(learn.record).startswith("learnt on box, on ")
    for name, value in here.shared().items():
        assert torch.allclose(there.shared()[name].cpu(), value.cpu(), rtol=1e-3, atol=1e-3), name
    assert there.result.objective == pytest.approx(here.result.objective, rel=1e-5)
    assert any(e.get("stage") == 1 for e in entries) and any("sending" in e.get("message", "") for e in entries)
    assert again.beads.rows[0].state == "excluded" and again.first is None
    # the model is one of this computer's: it draws, and saves
    assert there.model.psf.grid.rho.device == here.model.psf.grid.rho.device


@posix
def test_stop_ends_a_learning_on_the_host_after_its_iteration(box):
    box()
    batch, optics, settings = _truth_batch()
    cancel = threading.Event()
    with remote.Learner("box") as learn:
        stopped = learn("calibrate_beads", batch, optics, settings, cancel=cancel,
                        progress=lambda entry: cancel.set() if "iteration" in entry else None)
    assert stopped.result.stop_reason == "cancelled"


@posix
def test_a_refusal_of_the_data_reads_as_it_does_here(box):
    box()
    batch, optics, settings = _truth_batch(2)
    with remote.Learner("box") as learn, pytest.raises(ValueError, match="^1 used beads: at least"):
        learn("half_splits", batch, optics, settings, [0])


WORKER = """
import json, os, sys, time
from smappy.decode_remote import read_message, write_message
out, end = sys.stdout.buffer, sys.argv[1]
write_message(out, b"INFO", json.dumps(dict(smappy="0.0.1", code=sys.argv[2], device="a GPU")).encode())
read_message(sys.stdin.buffer)
if end == "killed":
    print("Killed", file=sys.stderr, flush=True); os._exit(137)
if end == "lost":
    print("Timeout, server box.example not responding.", file=sys.stderr, flush=True); os._exit(255)
"""


@posix
@pytest.mark.parametrize("how, says", [
    ("lost", "lost the connection to box .*not responding.*Nothing was saved: calibrate again"),
    ("killed", "the learning on box ended early: Killed.*Nothing was saved")])
def test_a_run_whose_connection_or_worker_ends_says_so(box, tmp_path, how, says):
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    box(f"{sys.executable} {script} {how} {remote.code_checksum()}; #")
    with remote.Learner("box") as learn, pytest.raises(remote.RemoteLearnError, match=says):
        learn("calibrate_beads")


@posix
def test_a_host_with_other_code_is_refused_unless_allowed_and_then_said(box, tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    command = f"{sys.executable} {script} lost another; #"
    box(command)
    with remote.Learner("box") as learn, pytest.raises(remote.RemoteLearnError, match="box has SMAPpy 0.0.1, this "
                                                       "computer .*nothing was sent"):
        learn("calibrate_beads")
    box(command, allow_other_version=True)
    with remote.Learner("box") as learn:
        with pytest.raises(remote.RemoteLearnError, match="lost the connection"):
            learn("calibrate_beads")
        assert "box has SMAPpy 0.0.1" in learn.record["warning"]


@posix
def test_an_old_smappy_there_and_a_host_not_known_are_said(box):
    box("echo \"smappy-decode: error: invalid choice: 'learn-psf' (choose from train)\" >&2; exit 2; #")
    with remote.Learner("box") as learn, pytest.raises(remote.RemoteLearnError, match="SMAPpy cannot learn a PSF"):
        learn("calibrate_beads")
    with pytest.raises(ValueError, match="no training host 'gone'"):
        remote.Learner("gone")


@posix
def test_a_worker_whose_computer_goes_away_ends(box):
    started = box()
    batch, optics, settings = _truth_batch()
    learn = remote.Learner("box")

    class Gone(Exception):
        pass

    def leave(entry):
        if "iteration" in entry:
            raise Gone
    with pytest.raises(Gone), learn:
        learn("calibrate_beads", batch, optics, settings, progress=leave)
    deadline = time.monotonic() + 30
    while started[0].poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    assert started[0].poll() is not None


# ------------------------------------------------------------------------- each method, as the window runs it

def _agree(here: dict, there: dict, tolerance=1e-3):
    assert here.keys() == there.keys()
    for name, value in here.items():
        assert torch.allclose(there[name].double().cpu(), value.double().cpu(), rtol=tolerance, atol=tolerance), name


@posix
@pytest.mark.slow
def test_the_pupil_model_of_the_window_runs_on_a_host_and_its_file_says_so(box, tmp_path):
    from smappy.calibrate.psf_methods import methods_of
    from smappy.calibrate.psf_run import calibrate
    from smappy.calibrate.pupil import RunSettings, SplineSettings
    from smappy.io.calibration import load_spline_calibration

    from uipsf_tests.test_psf_window import CAMERA, DETECTION, MODEL, OPTICS, stack_file
    box()
    (tmp_path / "beads").mkdir()

    class Folders:                                      # the fixture's maker, its folder ours
        mktemp = staticmethod(lambda name: tmp_path / "beads")
    path = stack_file.__wrapped__(Folders)
    path = path[0] if isinstance(path, tuple) else path
    method = next(m for m in methods_of("beads in a z stack") if m.key == "pupil")
    inputs = {"optics": OPTICS, "model": MODEL, "detection": DETECTION, "spline": SplineSettings(), "camera": CAMERA,
              "run": RunSettings(run_on="box")}
    run = calibrate(method, False, [str(path)], inputs)
    assert "learnt on box" in method.summary(run) and "SMAPpy" not in run.extra.get("warning", "")
    saved = load_spline_calibration(run.saved)
    assert saved.parameters["learnt_on"]["host"] == "box"
    assert len(method.pages(run)) > 3
    halves = method.halves(run, inputs, splits=1)
    assert halves is None or run.result.cal.halves is not None


@posix
@pytest.mark.slow
def test_in_situ_on_a_host_gives_the_model_learnt_here(box, tmp_path_factory, monkeypatch):
    from smappy.calibrate.insitu_run import InSituModelSettings, run_insitu
    from smappy.calibrate.pupil import RunSettings

    import uipsf.workflows
    from uipsf_tests import test_insitu_run as insitu
    monkeypatch.setattr(uipsf.workflows, "insitu_model", insitu.small_model)
    box()
    path, _ = insitu.movie_file.__wrapped__(tmp_path_factory)
    runs = [run_insitu([path], insitu.OPTICS_SETTINGS, insitu.small(),
                       InSituModelSettings(astigmatism_nm=43.0, max_rounds=1), insitu.SELECTION,
                       camera=insitu.CAMERA, run=RunSettings(save_model=False, run_on=where))
            for where in ("here", "box")]
    here, there = runs
    _agree(here.cal.shared(), there.cal.shared(), 5e-3)
    assert there.cal.beads.used == here.cal.beads.used and there.cal.learnt_on["host"] == "box"
    assert len(there.rois.units.regions) == len(here.rois.units.regions)      # this computer kept its own whole


@posix
@pytest.mark.slow
def test_molecules_on_the_coverslip_on_a_host_give_the_model_learnt_here(box, tmp_path):
    from smappy.calibrate.molecule_stack import MoleculeStackSettings
    from smappy.calibrate.molecule_stack_run import run_molecule_stack
    from smappy.calibrate.pupil import BeadSettings, OpticsSettings, PSFModelSettings, RunSettings

    from uipsf_tests import test_molecule_stack as stacks
    box()
    truth = stacks.write_sweeps(tmp_path, stacks.OPTICS, files=1, sweeps=2, per_frame=4, step_nm=100.0,
                                span_nm=600.0, focus_um=(50.0,))
    optics = OpticsSettings(NA=1.45, wavelength_nm=680.0, n_immersion=1.518, n_medium=1.334, pixel_x_nm=110.0,
                            pixel_y_nm=110.0)
    here, there = (run_molecule_stack(truth["paths"], optics, BeadSettings(psf=PSFModelSettings(zernike_order=2)),
                                      MoleculeStackSettings(molecules=40, roi_px=13, max_rounds=1),
                                      run=RunSettings(save_model=False, run_on=where), camera=stacks.CAMERA,
                                      device="cpu")
                   for where in ("here", "box"))
    _agree(here.cal.shared(), there.cal.shared(), 5e-3)
    assert there.cal.learnt_on["host"] == "box"


@posix
@pytest.mark.long
def test_a_4pi_bead_model_learnt_on_a_host_is_the_one_learnt_here(box, tmp_path):
    box()
    here, there = (_fourpi(tmp_path, run_on=where) for where in ("here", "box"))
    assert there.result.objective == pytest.approx(here.result.objective, rel=1e-3)
    assert there.learnt_on["host"] == "box" and here.learnt_on is None and there.recipe == here.recipe


def _fourpi(tmp_path, **kwargs):
    from smappy import fourpi
    from smappy.calibrate.fourpi_beads import learn, scan_beads
    from smappy.channels import from_corners

    from uipsf_tests import test_fourpi_beads_window as beads
    layout = from_corners([4, 54, 104, 154], [2] * 4, 44, 44, flip_x=[0, 0, 1, 1])
    path, _ = beads._dcimg_scan(tmp_path / kwargs["run_on"], fourpi.model_calibration(), layout,
                                np.array([[22.0, 22.0]]), n=9, step_nm=60.0)
    found, _, _ = scan_beads([path], beads._settings(), beads.CAMERA)
    return learn(found, NA=1.35, wavelength_nm=660, n_imm=1.406, pixel_size_nm=100, steps_rad=(0.0,),
                 maps=[np.eye(3)] * 4, **kwargs)


@posix
@pytest.mark.slow
def test_a_4pi_learning_travels_to_a_host_and_is_stopped_there(box, tmp_path):
    box()
    cancel = threading.Event()
    fit = _fourpi(tmp_path, run_on="box", cancel=cancel,
                  progress=lambda entry: cancel.set() if "sending" in entry.get("message", "") else None)
    assert fit.result.stop_reason == "cancelled" and fit.model.n_channels == 4


@posix
@pytest.mark.long
def test_4pi_in_situ_learns_and_judges_on_a_host(box, tmp_path, monkeypatch):
    from smappy.calibrate import pupil

    from uipsf_tests import test_fourpi_insitu_method as insitu
    box()
    on_box = lambda **kw: pupil.RunSettings(run_on="box", **kw)  # noqa: E731
    monkeypatch.setattr(insitu, "RunSettings", on_box)
    insitu.test_the_window_method_learns_a_4pi_movie_and_its_held_out_molecules_prefer_it(tmp_path)


# --------------------------------------------------------------------------- the window and the plugin

def test_run_on_is_offered_by_the_methods_uipsf_learns_and_lists_the_hosts(tmp_path):
    from dataclasses import replace

    from PySide6.QtWidgets import QApplication
    from smappy.calibrate.psf_window import PSFCalibrationWindow, _learnt_with
    from smappy.calibrate.pupil import RunSettings
    from smappy.plugins.psf_calibration import PSFCalibration
    QApplication.instance() or QApplication([])
    jobs.set_hosts([jobs.Host("gpu1", "gpu1.example")])
    window = PSFCalibrationWindow([])
    field = window.run_form.fields["run_on"]

    def offered():
        return not field.isHidden() and not window.run_form.isHidden()
    window.method_box.setCurrentText("pupil model (uiPSF)")
    assert offered() and [field.widget.itemText(i) for i in range(field.widget.count())] == ["this computer", "gpu1"]
    window.method_box.setCurrentText("bead average")
    assert not offered()
    window.method_box.setCurrentText("pupil model (uiPSF)")
    window.run_form.set(RunSettings(run_on="gpu1"))
    assert window._part("run").run_on == "gpu1"
    # a saved run opened again leaves where to learn as it is now
    window._restore({"run": RunSettings(save_model=False, run_on="a host of last year")})
    assert window._part("run").run_on == "gpu1" and window._part("run").save_model is False
    run = RunSettings()
    assert _learnt_with({"run": run}) == _learnt_with({"run": replace(run, run_on="gpu1")})
    window.close()
    plugin = PSFCalibration()
    for method, shown in (("pupil", True), ("insitu", True), ("molecules", True), ("average", False)):
        settings = replace(PSFCalibration.Settings(), method=method)
        assert plugin.describe(None, settings).shown["run.run_on"] is shown
