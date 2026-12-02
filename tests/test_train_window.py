"""The DECODE training window (`smappy.gui.train_window`): preparing a job from a movie, the list, the curves.

Torch-free, as the window is: the prefit is SMAPpy's own Spline 3D, the job a folder of files.  The
training itself, here, is tests/decode_tests/test_train_window_run.py.
"""
import json
import sys

import numpy as np
import pytest
import tifffile

from smappy.io.calibration import SplineCalibration, save_spline_calibration


def _calibration(path):
    """A round spline, 21 x 21 pixels and 41 slices of 50 nm, the PSF widening away from focus."""
    z = np.arange(41) - 20.0
    yy, xx = np.mgrid[:21, :21] - 10.0
    stack = np.stack([np.exp(-0.5 * (xx ** 2 + yy ** 2) / (1.3 + 0.002 * k ** 2) ** 2) for k in z])
    stack /= stack.sum(axis=(1, 2)).max()
    from smappy.calibrate.core import spline_coefficients
    cal = SplineCalibration(spline_coefficients(stack.astype(np.float32)), dz=50.0, z0=20.0, x0=10.0, em_on=False)
    save_spline_calibration(path, cal)
    return path


@pytest.fixture
def movie(tmp_path):
    """300 frames of 48 x 48 with spots drawn with the calibration, an sCMOS-like camera."""
    from smappy.io.calibration import load_spline_calibration
    from smappy.simulate.camera import _camera, _draw_spline
    cal_path = _calibration(tmp_path / "beads.h5")
    cal = load_spline_calibration(cal_path)
    rng = np.random.default_rng(2)
    n_frames = 300
    frame = np.repeat(np.arange(n_frames), rng.poisson(4, n_frames))
    xy = rng.uniform(6, 42, (len(frame), 2))
    image = np.full((n_frames, 48, 48), 20.0)
    _draw_spline(image, frame, xy, rng.uniform(-400, 400, len(frame)), rng.normal(3000, 500, len(frame)), cal)
    frames = np.stack([_camera(image[k], np.random.default_rng(k), 0.5, 100.0, 1.5) for k in range(n_frames)])
    path = tmp_path / "data" / "cells.tif"
    path.parent.mkdir()
    tifffile.imwrite(path, frames, photometric="minisblack")
    return path, cal_path


def _prepare_settings(movie, cal_path, model="decode"):
    """The DECODE model's by default: these tests are of its job; the optimised model's are
    tests/test_netfit_job.py."""
    from smappy.gui.train_window import PrepareSettings
    from smappy.plugins.fit import CameraSettings
    return PrepareSettings(movie=str(movie), calibration=str(cal_path), density="HD", prefit_frames=150,
                           model=model,
                           camera=CameraSettings(conversion=0.5, offset=100.0, pixelsize_um=0.1, em_on=False))


def test_a_job_prepared_from_a_movie_lands_beside_it_and_is_listed(movie):
    from smappy.gui.train_window import default_folder, estimate_settings, run_prefit, with_settings, write_job
    from smappy.training import job as jobfile
    from smappy.training import jobs
    path, cal_path = movie
    prepared = run_prefit(_prepare_settings(path, cal_path))
    est = prepared.estimates
    assert est.n_localizations > 100 and 2000 < est.intensity_mu_sig[0] < 4500
    edited = estimate_settings(est)
    edited.photons, edited.z_min_nm, edited.z_max_nm = 3333.0, -500.0, 500.0     # as typed in the form
    folder = write_job(prepared, with_settings(est, edited), default_folder(path, cal_path))
    assert folder.parent == path.parent / "cells_decode" and folder.name.startswith("beads_")
    job, params = jobfile.read(folder)
    assert params["Simulation"]["intensity_mu_sig"][0] == 3333.0
    assert params["Simulation"]["emitter_extent"][2] == [-500, 500]
    assert job.data["path"] == str(path.resolve()) and job.camera["e_per_adu"] == 0.5
    assert jobfile.check(folder) == []
    assert any(e.folder == str(folder.resolve()) for e in jobs.entries())
    assert default_folder(path, cal_path) != folder                    # a second job does not overwrite it


def test_the_progress_curves_say_where_a_training_is_and_how_long_it_has_left(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from smappy.gui.train_window import draw_progress
    from smappy.training import progress
    progress.append(tmp_path, "start", 0, epochs=100)
    for e in range(5):
        progress.append(tmp_path, "epoch", e, loss_train=None if e == 0 else 500.0 - e, loss_test=480.0 - e,
                        seconds=12.0, metrics={"jaccard": 0.1 * e, "rmse_lat_nm": 40.0, "rmse_ax_nm": 60.0})
    text = draw_progress(Figure(), progress.read(tmp_path))
    assert text == "epoch 4 of at most 100, 12.0 s an epoch, 1 min so far, at most 19 min left"
    progress.append(tmp_path, "finished", 4, converged=True)
    assert draw_progress(Figure(), progress.read(tmp_path)).endswith("1 min in all")   # no time left
    assert draw_progress(Figure(), []) == "no epoch yet"


def test_the_window_lists_the_jobs_and_says_why_it_cannot_train_without_torch(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.gui import train_window
    from smappy.training import jobs, progress
    folder = tmp_path / "job"
    folder.mkdir()
    (folder / "job.json").write_text(json.dumps({}))
    progress.append(folder, "start", 0, epochs=10)
    jobs.add(folder)
    w = train_window.TrainWindow()
    try:
        # by the folder, not its name: the worker's list holds other tests' jobs, some called "job" too
        from PySide6.QtCore import Qt
        rows = {str(w.job_list.item(i, 0).data(Qt.UserRole)): i for i in range(w.job_list.rowCount())}
        row = rows[str(folder)]
        assert w.job_list.item(row, 0).text() == train_window.SYMBOLS["failed"]      # running, and no lock: died
        assert w.job_list.item(row, 2).text().startswith("died")
        w.job_list.setCurrentCell(row, 0)
        monkeypatch.setattr(train_window, "torch_here", lambda: False)
        w.start()
        assert "no torch" in w.train_note.text()
        w.stop()
        assert (folder / "STOP").exists()
    finally:
        w.close()
        w.timer.stop()


def test_starting_here_runs_this_pythons_decode_cli_detached_with_its_log(tmp_path, monkeypatch):
    from smappy.gui import train_window
    seen = {}

    class Fake:
        def __init__(self, command, **kw):
            seen.update(command=command, **kw)
    monkeypatch.setattr(train_window.subprocess, "Popen", Fake)
    train_window.start_here(tmp_path, train_window.TrainSettings(epochs=7, device="mps"))
    assert seen["command"][:4] == [sys.executable, "-m", "decode_smlm.cli", "train"]
    command = seen["command"]
    assert command[5:9] == ["--epochs", "7", "--device", "mps"] and seen["cwd"] == str(tmp_path)
    assert (tmp_path / "train.log").exists()
    # the Train tab's rule goes along; without the tick every epoch is trained
    rule = json.loads(command[command.index("--stop-rule") + 1])
    assert rule == {"window": 100, "min_epochs": 150, "loss_tol": 0.01, "jaccard_tol": 0.005, "eff_tol": 0.005}
    train_window.start_here(tmp_path, train_window.TrainSettings(epochs=7, until_converged=False))
    assert seen["command"][-1] == "--all-epochs" and "--stop-rule" not in seen["command"]
    # the joint bounds, on unless turned off
    assert "--no-joint-bounds" not in seen["command"]
    train_window.start_here(tmp_path, train_window.TrainSettings(joint_bounds=False))
    assert "--no-joint-bounds" in seen["command"]


def test_a_sparse_movie_is_prefitted_further_until_molecules_were_fully_on_often_enough(movie):
    from decode_smlm.prefit import FULLY_ON_ENOUGH
    from smappy.gui.train_window import run_prefit
    path, cal_path = movie
    settings = _prepare_settings(path, cal_path)
    settings.prefit_frames = 10
    messages = []
    prepared = run_prefit(settings, report=messages.append)
    assert any("too few" in m["message"] for m in messages)
    assert prepared.estimates.n_fully_on >= FULLY_ON_ENOUGH or prepared.estimates.n_localizations > 600


def test_the_crlb_reference_is_the_gaussian_bound_of_a_bright_spot_and_doubles_in_variance_with_em_gain(tmp_path):
    from smappy.io.calibration import load_spline_calibration
    from smappy.training.reference import crlb_reference
    cal = load_spline_calibration(_calibration(tmp_path / "beads.h5"))
    params = {"Simulation": {"intensity_mu_sig": [4000.0, 0.0], "bg_uniform": [0.01, 0.02],
                             "emitter_extent": [None, None, [0.0, 0.0]]},
              "Camera": {"px_size": [100.0, 100.0], "em_gain": None}}
    # a Gaussian of sigma 1.3 px at focus, without background: sigma_a / sqrt(N) an axis, sigma_a^2
    # = sigma^2 + a^2 / 12 for pixels of size a (Thompson et al. 2002; Mortensen et al. 2010 add a
    # factor near 1 for an MLE without background)
    from smappy.simulate.camera import _draw_spline
    spot = np.zeros((1, 13, 13))
    _draw_spline(spot, np.zeros(1, int), np.full((1, 2), 6.0), np.zeros(1), np.full(1, 4000.0), cal)
    n = spot.sum()                 # this calibration is normalised on its widest slice: 38 % at focus
    expected = np.sqrt(2) * np.sqrt(1.3 ** 2 + 1 / 12) * 100.0 / np.sqrt(n)
    found = crlb_reference(params, cal, spots=200)
    assert found["lateral_nm"] == pytest.approx(expected, rel=0.1)
    params["Camera"]["em_gain"] = 300.0
    assert crlb_reference(params, cal, spots=200)["lateral_nm"] == pytest.approx(np.sqrt(2) * found["lateral_nm"], rel=1e-3)


def test_the_rmse_panel_draws_the_curves_alone(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from smappy.gui.train_window import draw_progress
    from smappy.training import progress
    progress.append(tmp_path, "start", 0, epochs=10)
    progress.append(tmp_path, "epoch", 0, loss_train=1.0, loss_test=1.0, seconds=1.0,
                    metrics={"jaccard": 0.5, "rmse_lat_nm": 40.0, "rmse_ax_nm": 60.0})
    figure = Figure()
    draw_progress(figure, progress.read(tmp_path))
    rmse = next(a for a in figure.axes if a.get_title().startswith("RMSE"))
    assert [line.get_label() for line in rmse.get_lines()] == ["lateral", "axial"]


def test_without_a_prefit_the_window_writes_the_job_from_the_estimates_typed_in(movie):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.gui import train_window
    from smappy.training import job as jobfile
    path, cal_path = movie
    w = train_window.TrainWindow()
    try:
        w.prepare_form.set(_prepare_settings(path, cal_path))
        w.estimate_form.set_values({"photons": 4321.0, "background_min": 15.0, "background_max": 90.0,
                                    "z_min_nm": -600.0, "z_max_nm": 600.0})
        assert w.estimate_form.isEnabled() and w.write_button.isEnabled()
        w.write()
        folder = w.selected_folder()
        assert folder is not None and "job written" in w.status_bar.currentMessage()
        job, params = jobfile.read(folder)
        sim = params["Simulation"]
        assert sim["intensity_mu_sig"][0] == 4321.0 and sim["bg_uniform"] == [15.0, 90.0]
        assert sim["emitter_extent"][2] == [-600, 600] and job.camera["e_per_adu"] == 0.5
        assert "microscope" in job.calibration and "em_on" in job.calibration    # for the fitter's check
        assert jobfile.check(folder) == []
    finally:
        w.close()
        w.timer.stop()


def test_the_window_takes_the_fitters_run_on_and_opens_the_training_hosts(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.gui import train_window
    from smappy.plugins.fit_decode import DecodeFitSettings
    opened = []
    w = train_window.TrainWindow(open_hosts=lambda: opened.append(True))
    try:
        settings = DecodeFitSettings()
        settings.source.path = str(tmp_path / "cells.tif")
        settings.model.run_on = "here"
        w.take_fitter(settings)
        assert w.prepare_form.value().movie == settings.source.path
        assert w.train_form.value().run_on == "here"
        w.hosts_button.click()
        assert opened == [True]
    finally:
        w.close()
        w.timer.stop()


def test_the_table_groups_the_states_running_first_with_a_symbol_each_and_marks_jobs_from_elsewhere():
    from smappy.gui.train_window import ORDER, found_row, job_row, state_text
    from smappy.training import jobs
    from smappy.training.remote import Found
    done = jobs.Status("finished", epoch=311, epochs=1000, converged=True,
                       last={"metrics": {"jaccard": 0.371, "rmse_lat_nm": 47.2}})
    assert done.group == "done" and state_text(done) == "done, converged at epoch 311"
    from smappy.gui.train_window import state_word
    assert state_word(done) == "done, converged"                          # the Follow line: no epoch
    row = job_row(jobs.Entry("/x/job"), done)
    assert row["result"] == "test set: Jaccard 0.371, lateral 47 nm" and row["run_on"] == "this computer"
    assert state_text(jobs.Status("finished", epoch=999)) == "done, all 1000 epochs"
    assert jobs.Status("stopped", epoch=40).group == "paused"
    assert [jobs.Status(s).group for s in ("interrupted", "error", "new", "running")] == \
        ["failed", "failed", "not started", "running"]
    assert state_text(jobs.Status("running", epoch=12, epochs=1000)) == "running, epoch 12 of 1000"
    other = found_row(Found("gpuvm", "~/smappy_training/theirs", "running", epoch=5))
    assert other["foreign"] and other["name"].endswith("theirs") and other["run_on"] == "gpuvm"
    assert ORDER[0] == "running" and ORDER[-1] == "done"


def test_a_job_can_start_from_a_model_of_the_same_network_and_refuses_another(movie, tmp_path):
    from smappy.gui.train_window import BASE_MODEL, default_folder, run_prefit, write_job
    from smappy.training import job as jobfile
    from smappy.training import model_file
    path, cal_path = movie
    prepared = run_prefit(_prepare_settings(path, cal_path))
    good, other = tmp_path / "earlier.safetensors", tmp_path / "other.safetensors"
    model_file.write(good, {"w": np.zeros(2, np.float32)},
                     {"method": "decode-v0.10.2", "architecture": "SigmaMUNet", "channels_in": 3})
    model_file.write(other, {"w": np.zeros(2, np.float32)},
                     {"method": "decode-v0.10.2", "architecture": "SigmaMUNet", "channels_in": 5})
    prepared.settings.start_from = str(good)
    folder = write_job(prepared, prepared.estimates, default_folder(path, cal_path))
    job, _ = jobfile.read(folder)
    assert job.base_model == BASE_MODEL and (folder / BASE_MODEL).read_bytes() == good.read_bytes()
    assert jobfile.check(folder) == []
    prepared.settings.start_from = str(other)
    with pytest.raises(ValueError, match="another network"):
        write_job(prepared, prepared.estimates, default_folder(path, cal_path))


def test_the_connection_guide_opens_above_preferences_and_outlives_it():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QDialog, QVBoxLayout
    app = QApplication.instance() or QApplication([])
    from smappy.gui import preferences
    dialog = QDialog()
    page = preferences.HostsPage()
    QVBoxLayout(dialog).addWidget(page)
    page.guide_button.click()
    guide = preferences._GUIDE
    # modal itself, so it can be scrolled while Preferences is open; not the dialog's child, so the
    # dialog going does not take it along (that crashed SMAPpy on macOS)
    assert guide.isModal() or guide.windowModality() == Qt.ApplicationModal
    assert guide.parent() is None and guide.current == "Panels/Training hosts"
    dialog.deleteLater()
    app.processEvents()
    assert guide.isVisible()
    guide.close()
    app.processEvents()


def test_a_prefit_whose_result_starts_the_simulated_frames_does_not_abort(movie, monkeypatch):
    """*Prefit*'s result starts the next job, the simulated frames, from the worker's own signal:
    the window replaced its QThread while that one was still winding down, and Qt aborted the
    program ("QThread: Destroyed while thread is still running") after every prefit with torch."""
    pytest.importorskip("PySide6")
    import time
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from smappy.gui import train_window
    path, cal_path = movie
    monkeypatch.setattr(train_window, "torch_here", lambda: True)
    monkeypatch.setattr(train_window, "simulated_frames", lambda params, cal, n_frames=2: np.zeros((n_frames, 40, 40)))
    w = train_window.TrainWindow()
    try:
        w.prepare_form.set(_prepare_settings(path, cal_path))
        w.prefit()
        deadline = time.monotonic() + 60
        while w.simulated is None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert w.prepared is not None and w.simulated is not None
        w.write()                                          # what was asked for when it crashed
        assert "job written" in w.status_bar.currentMessage()
    finally:
        if w._thread is not None:
            w._thread.quit()
            w._thread.wait()
        w.close()
        w.timer.stop()


def test_the_curves_leave_the_first_epochs_out_of_their_range_and_show_the_efficiencies():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from smappy.gui.train_window import draw_progress
    lines = [{"kind": "start", "epoch": 0, "epochs": 1000}]
    for e in range(200):
        far = e < 3                                   # the first epochs: a loss of thousands, an RMSE of 400 nm
        lines.append({"kind": "epoch", "epoch": e, "loss_train": 5000.0 if far else 300.0 - 0.1 * e,
                      "loss_test": 4000.0 if far else 290.0 - 0.1 * e, "seconds": 9.0,
                      "metrics": {"jaccard": 0.3, "rmse_lat_nm": 400.0 if far else 45.0, "rmse_ax_nm": 70.0,
                                  "eff_lat": 0.2, "eff_ax": 0.25, "crlb_width_lat": 1.9, "crlb_width_ax": 2.1,
                                  "pixel_hist_rows": [12] * 10 + [8] * 10, "pixel_hist_cols": [10] * 20}})
    figure = Figure()
    draw_progress(figure, lines)
    loss, jaccard, pixels, rmse, crlb, seconds = figure.axes[:6]
    assert loss.get_ylim()[1] < 400 and rmse.get_ylim()[1] < 100      # the first epochs beyond the edge
    assert rmse.get_ylim()[0] > 30                                     # no CRLB line stretches it down
    assert crlb.get_title() == "error / CRLB, width (test set)" and crlb.get_ylim()[0] < 1.0 < crlb.get_ylim()[1]
    assert pixels.get_title() == "pixelation, epoch 199" and seconds.get_title() == "seconds an epoch"
    # the stop rule's window: shaded once, and a line at its median, on the curves it judges
    assert len(jaccard.patches) == 1 and any(line.get_linestyle() == "--" for line in jaccard.lines)


def test_the_bottom_row_splits_the_latest_error_over_crlb_by_neighbour_and_frames_against_each_bound():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from smappy.gui.train_window import draw_progress
    edges = [0, 200, 400, 600, 800, 1200, 2000]
    by_neighbour = {"edges_nm": edges, "n": [30, 80, 120, 150, 300, 400, 200],
                    "single_lat": [3.0, 2.2, 1.6, 1.3, 1.15, 1.1, 1.1], "joint_lat": [1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1],
                    "context_lat": [1.4] * 7, "single_ax": [2.5] * 7, "joint_ax": [None] + [1.2] * 6,
                    "context_ax": [1.5] * 7}
    by_frames = {"frames": [1, 2, 3], "n": [100, 400, 300], "single_lat": [1.5, 1.2, 1.0],
                 "joint_lat": [1.1, 0.9, 0.7], "context_lat": [1.1, 1.1, 1.1], "single_ax": [1.4] * 3,
                 "joint_ax": [1.1] * 3, "context_ax": [1.1] * 3}
    metrics = {"jaccard": 0.5, "rmse_lat_nm": 30.0, "rmse_ax_nm": 50.0, "crlb_width_lat": 1.6, "crlb_width_ax": 1.7,
               "crlb_width_lat_context": 1.1, "crlb_width_ax_context": 1.2,
               "crlb_by_neighbour": by_neighbour, "crlb_by_frames_on": by_frames}
    lines = [{"kind": "start", "epoch": 0, "epochs": 10}] + [
        {"kind": "epoch", "epoch": e, "loss_train": 10.0, "loss_test": 9.0, "seconds": 1.0, "metrics": metrics}
        for e in range(10)]
    figure = Figure()
    draw_progress(figure, lines)
    crlb = figure.axes[4]
    assert [line.get_label() for line in crlb.lines if not line.get_label().startswith("_")][:4] == \
        ["lateral", "axial", "lateral, joint", "axial, joint"]
    lateral, axial, frames = figure.axes[6:9]
    assert lateral.get_title() == "lateral by neighbour, epoch 9" and frames.get_title() == "lateral by frames on, epoch 9"
    drawn = {line.get_label(): line.get_ydata() for line in lateral.lines if not line.get_label().startswith("_")}
    assert set(drawn) == {"alone", "+ neighbours", "+ neighbours, frames"}
    assert drawn["alone"][0] == 3.0 and len(drawn["alone"]) == 7 == len(lateral.get_xticks())   # the last open
    assert np.isnan(next(line for line in axial.lines if line.get_label() == "+ neighbours").get_ydata()[0])
    assert [t.get_text() for t in lateral.get_xticklabels()][-1] == ">2000"
    # a training from before: the row says so
    old = [dict(line, metrics={"jaccard": 0.5}) if line["kind"] == "epoch" else line for line in lines]
    figure = Figure()
    draw_progress(figure, old)
    assert not figure.axes[6].axison and "not reported" in figure.axes[6].texts[0].get_text()


def test_the_follow_line_says_what_the_stop_rule_waits_for():
    from smappy.gui.train_window import rule_line
    lines = [{"kind": "start", "epoch": 0, "epochs": 1000, "stop_rule": {"window": 100, "min_epochs": 150, "smooth": 11,
              "fall_from": 10, "loss_tol": 0.01, "jaccard_tol": 0.005, "eff_tol": 0.005, "rmse_tol": 0.01}}]
    for e in range(200):
        lines.append({"kind": "epoch", "epoch": e, "loss_test": 300.0 - 0.5 * e,
                      "metrics": {"jaccard": 0.3, "eff_lat": 0.2, "eff_ax": 0.2, "rmse_lat_nm": 45.0, "rmse_ax_nm": 70.0}})
    said = rule_line(lines)
    assert said.startswith("waiting for: loss (") and "of its fall" in said and "settled: Jaccard" in said
    assert rule_line([dict(lines[0], stop_rule=None)] + lines[1:]) == \
        "trains every epoch (stop when it no longer improves is off)"
    done = lines + [{"kind": "finished", "epoch": 199, "converged": True}]
    assert rule_line(done).startswith("converged at epoch 199")



def test_a_typed_density_reaches_both_kinds_of_job_and_hd_is_the_default(movie):
    """HD (1 per µm²) the default, UHD beside it, any other typed under *manual*; the jobs take molecules
    in 40 x 40 pixels, 16 µm² at 100 nm (plex-plan §16, 2026-11-22)."""
    from dataclasses import replace

    from smappy.gui.train_window import (
        EstimateSettings,
        PrepareSettings,
        method_params,
        netfit_params,
        prepared_by_hand,
        per_um2,
    )
    assert PrepareSettings().density == "HD" and per_um2(PrepareSettings()) == 1.0
    path, cal_path = movie
    typed = replace(_prepare_settings(path, cal_path), density="manual", density_manual=0.5)
    prepared = prepared_by_hand(typed, EstimateSettings(photons=3000.0, photons_sd=500.0, background_min=10.0,
                                                        background_max=60.0, z_min_nm=-300.0, z_max_nm=300.0))
    assert method_params(prepared, prepared.estimates)["Simulation"]["emitter_av"] == pytest.approx(8.0)
    assert netfit_params(prepared, prepared.estimates)["simulation"]["density_per_40px"] == pytest.approx(8.0)


def test_trying_a_model_that_finds_more_molecules_than_it_was_trained_at_advises_a_higher_density():
    """Fig. 2c's live cell: trained at HD the network found half what it did at 2 per µm² (plex-plan §16)."""
    from smappy.gui.train_window import crowding_warning, per_um2_of
    # 16 in 40 x 40 pixels of 100 nm: 1 per µm²
    assert per_um2_of(16.0, [100.0, 100.0]) == pytest.approx(1.0)
    assert crowding_warning(0.8, 1.0) == "" and crowding_warning(float("nan"), 1.0) == ""
    assert "UHD" in crowding_warning(1.9, 1.0)
    assert "at least 4.0" in crowding_warning(4.0, 2.5)


@pytest.fixture
def gaussian_movie(tmp_path):
    """300 frames of 48 x 48 with Gaussian spots 120 to 160 nm wide on 100 nm pixels: 2D data, no beads."""
    from smappy.simulate.camera import _camera, _draw
    rng = np.random.default_rng(3)
    n_frames = 300
    frame = np.repeat(np.arange(n_frames), rng.poisson(4, n_frames))
    xy = rng.uniform(6, 42, (len(frame), 2))
    s = rng.uniform(1.2, 1.6, len(frame)) * np.sqrt(2)
    image = np.full((n_frames, 48, 48), 20.0)
    _draw(image, frame, xy, rng.normal(3000, 500, len(frame)), s, s)
    frames = np.stack([_camera(image[k], np.random.default_rng(k), 0.5, 100.0, 1.5) for k in range(n_frames)])
    path = tmp_path / "data" / "flat.tif"
    path.parent.mkdir()
    tifffile.imwrite(path, frames, photometric="minisblack")
    return path


@pytest.mark.parametrize("model", ["optimised", "decode"])
def test_a_gaussian_job_draws_the_widths_the_prefit_found_with_its_z_the_width(gaussian_movie, model):
    from smappy.calibrate import gaussian_psf
    from smappy.gui.train_window import default_folder, edited, estimate_settings, run_prefit, write_job
    from smappy.io.calibration import load_spline_calibration
    from smappy.training import job as jobfile
    settings = _prepare_settings(gaussian_movie, "", model=model)
    settings.psf = "gaussian"
    prepared = run_prefit(settings)
    lo, hi = prepared.sigma_nm
    # the drawn 120 -- 160 nm, widened at the top; the bottom the default lowest, whatever the fits' low end
    assert lo == 75.0 and 155 < hi < 200
    assert prepared.estimates.z_nm == pytest.approx(((lo - hi) / 2, (hi - lo) / 2))
    form = estimate_settings(prepared.estimates, sigma_nm=prepared.sigma_nm)
    form.sigma_min_nm, form.sigma_max_nm = 110.0, 170.0              # as typed in the form
    prepared, est = edited(prepared, form)
    folder = write_job(prepared, est, default_folder(gaussian_movie, None))
    assert folder.name.startswith("gaussian_")
    job, params = jobfile.read(folder)
    assert job.calibration["psf"]["sigma_nm"] == [110.0, 170.0] and job.calibration["source"] is None
    cal = load_spline_calibration(folder / job.calibration["file"])
    assert gaussian_psf.record(cal)["sigma_ref_nm"] == 140.0
    z = params["simulation"]["z_nm"] if model == "optimised" else params["Simulation"]["emitter_extent"][2]
    assert list(z) == [-30, 30]
    assert jobfile.check(folder) == []


def test_without_a_prefit_a_gaussian_job_takes_the_widths_typed_in(gaussian_movie):
    from smappy.gui.train_window import EstimateSettings, edited, prepared_by_hand
    settings = _prepare_settings(gaussian_movie, "", model="optimised")
    settings.psf = "gaussian"
    typed = EstimateSettings(sigma_min_nm=100.0, sigma_max_nm=200.0)
    prepared = prepared_by_hand(settings, typed)
    assert prepared.sigma_nm == (100.0, 200.0) and prepared.calibration.parameters["gaussian"]["sigma_ref_nm"] == 150.0
    _, est = edited(prepared, typed)
    assert est.z_nm == (-50.0, 50.0)


def test_two_gaussian_channels_take_gaussian_2d_2cs_registration_and_the_second_channels_width_ratio(tmp_path):
    """A split movie, its halves 1.1 and 1.4 pixels wide: the prefit measures the map from the movie, the
    job's calibration is two Gaussian channels on one width axis with that map, the second 1.27 times as wide."""
    from test_dual_gauss_fit import movie as split_movie
    from test_dual_gauss_fit import transform as split_transform

    from smappy.calibrate import gaussian_psf
    from smappy.calibrate.dual import load_dual_color_calibration
    from smappy.gui.train_window import PrepareSettings, run_prefit, write_job
    from smappy.netfit.prefit_two import is_dual
    from smappy.plugins.fit import CameraSettings, ChannelTransformSettings
    from smappy.training import job as jobfile
    truth = split_transform()
    stack, _ = split_movie(300, np.random.default_rng(4), truth)
    path = tmp_path / "split.tif"
    tifffile.imwrite(path, (stack + 100).astype(np.uint16), photometric="minisblack")
    s = PrepareSettings(movie=str(path), psf="gaussian", density="HD", prefit_frames=150, model="optimised",
                        camera=CameraSettings(conversion=1.0, offset=100.0, pixelsize_um=0.1, em_on=False),
                        registration=ChannelTransformSettings(map="movie", calibrate_frames=200, calibrate_skip=0))
    s.channels.split, s.channels.layout, s.channels.main_channel = "two channels", "up-down", "upper"
    prepared = run_prefit(s)
    assert prepared.two is not None and prepared.two.kind == "colour"
    assert prepared.ratio == pytest.approx(1.4 / 1.1, rel=0.03)
    lo, hi = prepared.sigma_nm
    assert lo < 110 < hi
    m = np.asarray(prepared.transform.transformation, float)
    np.testing.assert_allclose(m / m[2, 2], truth.transformation, atol=0.05)     # projective: up to a scale
    folder = write_job(prepared, prepared.estimates, tmp_path / "job")
    job, params = jobfile.read(folder)
    assert params["channels"] is not None and jobfile.check(folder) == []
    cal_path = folder / job.calibration["file"]
    assert is_dual(cal_path)
    cal = load_dual_color_calibration(cal_path)
    rec = gaussian_psf.record(cal)
    assert rec["ratio"] == pytest.approx(prepared.ratio) and gaussian_psf.record_of_file(cal_path) == rec
    # one z, both channels: the second's plane as wide as the main's times the ratio
    k = cal.main.psf.shape[0] // 2
    width = lambda p: np.sqrt((p.sum(0) * (np.arange(p.shape[1]) - (p.shape[1] - 1) / 2) ** 2).sum() - 1 / 12)
    assert width(cal.secondary.psf[k]) / width(cal.main.psf[k]) == pytest.approx(prepared.ratio, rel=2e-3)
    np.testing.assert_allclose(cal.transformation, prepared.transform.transformation)


def test_two_gaussian_channels_train_only_networks_that_read_two(gaussian_movie):
    from smappy.gui.train_window import two_channel_problem
    s = _prepare_settings(gaussian_movie, "", model="decode")
    s.psf = "gaussian"
    s.channels.split = "two channels"
    assert "two-channel" in two_channel_problem(s) or "choose one as model" in two_channel_problem(s)
    s.channels.split, s.model = "whole chip", "plexlike"
    assert "choose two channels" in two_channel_problem(s)


def test_the_form_shows_a_gaussians_widths_and_for_two_channels_their_registration(tmp_path, capsys):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.gui import train_window
    w = train_window.TrainWindow()
    shown, est_shown = {}, {}
    w.prepare_form.set_shown = shown.update
    w.estimate_form.set_shown = est_shown.update
    try:
        w.prepare_form.set_values({"psf": "gaussian"})
        w._prepare_changed()
        assert shown["calibration"] is False and shown["channels"] is True and shown["registration"] is False
        assert est_shown["sigma_min_nm"] and not est_shown["z_min_nm"] and not est_shown["sigma_ratio"]
        w.prepare_form.set_values({"channels.split": "two channels"})
        w._prepare_changed()
        assert shown["registration"] is True and shown["two_channels"] is True
        assert shown["two_channels.kind"] is False and shown["two_channels.move"] is False
        assert shown["registration.path"] is False and shown["registration.over_time"] is False
        assert est_shown["sigma_ratio"]
        w.prepare_form.set_values({"psf": "calibration"})
        w._prepare_changed()
        assert shown["calibration"] is True and shown["channels"] is False and est_shown["z_min_nm"]
        assert "DECODE training:" not in capsys.readouterr().out          # the handler said no error
    finally:
        w.close()
        w.timer.stop()


def test_molecules_move_trains_a_tracking_model_with_speeds_and_diffusion_in_pixels_per_own_frame(movie):
    """*molecules move* (docs/tracking-network-plan.md): the motion settings in the job, from µm/s and µm²/s at
    the camera's pixel and frame time, and the track outputs Fit moving spots (network) reads."""
    from dataclasses import replace

    from smappy.gui.train_window import EstimateSettings, MotionPrepare, netfit_params, prepared_by_hand
    from smappy.plugins.fit import CameraSettings
    path, cal_path = movie
    s = _prepare_settings(path, cal_path, model="optimised")
    s = replace(s, camera=CameraSettings(conversion=0.5, offset=100.0, pixelsize_um=0.1, em_on=False,
                                         frame_time_ms=50.0),
                motion=MotionPrepare(on=True, excitation="alternating", speed_min_um_s=0.2, speed_max_um_s=1.0,
                                     diffusion_min=0.01, diffusion_max=0.1))
    prepared = prepared_by_hand(s, EstimateSettings(photons=3000.0, photons_sd=500.0, background_min=10.0,
                                                    background_max=60.0, z_min_nm=-300.0, z_max_nm=300.0))
    params = netfit_params(prepared, prepared.estimates)
    m = params["simulation"]["motion"]
    # own frames 100 ms apart (every other 50 ms frame), pixels of 0.1 µm: 0.2 µm/s is 0.2 px an own frame
    assert m["speed_px"] == pytest.approx([0.2, 1.0])
    assert m["step_px"] == pytest.approx([np.sqrt(2 * 0.01 * 0.1) / 0.1, np.sqrt(2 * 0.1 * 0.1) / 0.1])
    assert m["kinds"] == pytest.approx([0.35, 0.35, 0.3]) and m["exposure"] == 0.5
    assert params["parts"]["backbone"]["settings"]["track"] == {"offsets": True, "state": 3, "sigma_floor_px": 0.05}
    # off: no motion and no track outputs
    plain = netfit_params(prepared_by_hand(replace(s, motion=MotionPrepare()), EstimateSettings()), prepared.estimates)
    assert plain["simulation"]["motion"] is None and "track" not in plain["parts"]["backbone"]["settings"]
    # the frame time is needed
    with pytest.raises(ValueError, match="frame time"):
        netfit_params(prepared_by_hand(replace(s, camera=CameraSettings(conversion=0.5, offset=100.0,
                                                                        pixelsize_um=0.1, em_on=False)),
                                       EstimateSettings()), prepared.estimates)


@pytest.fixture
def split_movie(tmp_path):
    """A split camera under alternating excitation, 300 frames of 48 x 96: the main (left) half lit in even frames,
    3000-photon spots on 20 photons of background; the other (right) in odd ones, 800-photon spots on 60.  A
    half's dark frames hold a little background only; each half has a broad static blob, lit with its laser."""
    from smappy.simulate.camera import _camera, _draw
    rng = np.random.default_rng(4)
    n = 300
    image = np.empty((n, 48, 96))
    image[:, :, :48] = np.where(np.arange(n) % 2 == 0, 20.0, 4.0)[:, None, None]
    image[:, :, 48:] = np.where(np.arange(n) % 2 == 1, 60.0, 8.0)[:, None, None]
    for parity, (x0, photons) in enumerate(((0, 3000.0), (48, 800.0))):
        frame = np.repeat(np.arange(parity, n, 2), rng.poisson(4, n // 2))
        xy = rng.uniform(6, 42, (len(frame), 2)) + [x0, 0]
        s = np.full(len(frame), 1.3 * np.sqrt(2))
        _draw(image, frame, xy, rng.normal(photons, photons / 6, len(frame)), s, s)
    # a cell's static structure in each half: broad, bright and lit with its laser -- no molecule
    yy, xx = np.mgrid[:48, :96]
    for x0, peak, parity in ((12, 400.0, 0), (84, 120.0, 1)):
        blob = peak * np.exp(-((xx - x0) ** 2 + (yy - 36) ** 2) / (2 * 4.0 ** 2))
        image[parity::2] += blob
    frames = np.stack([_camera(image[k], np.random.default_rng(k), 0.5, 100.0, 1.5) for k in range(n)])
    path = tmp_path / "data" / "split.tif"
    path.parent.mkdir()
    tifffile.imwrite(path, frames, photometric="minisblack")
    return path


def test_molecules_move_on_a_split_camera_prefits_each_half_in_its_own_frames_and_writes_a_job_each(split_movie):
    """A tracking model per half (`run_prefit_halves`, `write_jobs`): each half cut as the fitter cuts it, read
    in the frames its laser lit, its photons and background its own, and a job each with moving molecules."""
    import json

    from smappy.gui.train_window import (MotionPrepare, PrepareSettings, default_folder, estimate_settings,
                                         run_prefit, write_jobs)
    from smappy.plugins.fit import CameraSettings, ChannelsSettings
    s = PrepareSettings(movie=str(split_movie), psf="gaussian", model="optimised", prefit_frames=150,
                        channels=ChannelsSettings(split="two channels", layout="right-left", main_channel="left"),
                        motion=MotionPrepare(on=True, excitation="alternating"),
                        camera=CameraSettings(conversion=0.5, offset=100.0, pixelsize_um=0.1, em_on=False,
                                              frame_time_ms=50.0))
    prepared = run_prefit(s)
    main, other = prepared.halves
    assert (main.half, other.half) == ("main", "other") and prepared.half == "main"
    assert main.own.startswith("even") and other.own.startswith("odd")
    # each half's own: its spots' photons and the background of the frames it is lit in; the static blobs, fitted
    # as spots of tens of thousands of photons in the raw frames, are not molecules (`dynamic_reader`)
    assert main.estimates.photons_range[1] > 2 * other.estimates.photons_range[1]
    # (the movie's spots last a frame, so the photons are read from the blinks: their mean, the truth's)
    assert 2400 < main.estimates.intensity_mu_sig[0] < 3800 and 600 < other.estimates.intensity_mu_sig[0] < 1050
    assert main.sigma_nm[0] == 75.0 and main.sigma_nm[1] < 250
    # the background under the molecules, from the static layer: its low end each half's lit level (20, 60), its
    # high end taking in the blob the molecules lie on too
    (lo_main, hi_main), (lo_other, hi_other) = main.estimates.background, other.estimates.background
    assert 12 < lo_main < 28 and 40 < lo_other < 70 and hi_main > 60 and hi_other > 100
    values = {h.half: estimate_settings(h.estimates, 1, h.sigma_nm) for h in prepared.halves}
    folders = write_jobs(prepared, values, default_folder(s.movie, None))
    assert [f.name.rsplit("_", 1)[1] for f in folders] == ["main", "other"]
    settings = [json.loads((f / "settings.json").read_text()) for f in folders]
    for job in settings:
        assert job["simulation"]["motion"]["exposure"] == 0.5
        assert job["parts"]["backbone"]["settings"]["track"]["offsets"]
    assert settings[0]["simulation"]["photons_range"][1] > settings[1]["simulation"]["photons_range"][1]


def test_the_window_shows_each_halfs_estimates_keeps_edits_across_the_switch_and_writes_both(split_movie):
    """*estimates of*: shown only for a model per half; switching shows the other half's, an edit of the one
    shown is kept, and *Write job* writes both halves with their own values."""
    import json

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.gui import train_window
    from smappy.plugins.fit import CameraSettings, ChannelsSettings
    s = train_window.PrepareSettings(movie=str(split_movie), psf="gaussian", model="optimised", prefit_frames=150,
                                     channels=ChannelsSettings(split="two channels", layout="right-left",
                                                               main_channel="left"),
                                     motion=train_window.MotionPrepare(on=True, excitation="alternating"),
                                     camera=CameraSettings(conversion=0.5, offset=100.0, pixelsize_um=0.1,
                                                           em_on=False, frame_time_ms=50.0))
    prepared = train_window.run_prefit(s)
    w = train_window.TrainWindow()
    try:
        w.prepare_form.set(s)
        w.show_prepared(prepared)
        assert w.estimate_form.value().half == "main"
        main_max = w.estimate_form.value().photons_max
        w.estimate_form.set_values({"photons_min": 123.0})               # an edit of the main half's
        w.estimate_form.set_values({"half": "other"})
        assert w.prepared.half == "other" and w.estimate_form.value().photons_max < main_max / 2
        w.estimate_form.set_values({"half": "main"})
        assert w.estimate_form.value().photons_min == 123.0               # kept across the switch
        w.write()
        assert "one per half" in w.status_bar.currentMessage()
        from pathlib import Path
        folder = Path(w.selected_folder())
        assert folder.name.endswith("_main")
        main = json.loads((folder / "settings.json").read_text())
        other = json.loads((folder.with_name(folder.name[:-5] + "_other") / "settings.json").read_text())
        assert main["simulation"]["photons_range"][0] == 123.0
        assert other["simulation"]["photons_range"][0] != 123.0
    finally:
        w.close()
        w.timer.stop()


def test_molecules_move_on_the_whole_chip_reads_every_frame_where_the_movie_is_lit_throughout(gaussian_movie):
    from smappy.gui.train_window import MotionPrepare, PrepareSettings, run_prefit
    from smappy.plugins.fit import CameraSettings
    s = PrepareSettings(movie=str(gaussian_movie), psf="gaussian", model="optimised", prefit_frames=150,
                        motion=MotionPrepare(on=True, excitation="alternating"),
                        camera=CameraSettings(conversion=0.5, offset=100.0, pixelsize_um=0.1, em_on=False,
                                              frame_time_ms=50.0))
    prepared = run_prefit(s)
    assert prepared.halves is None and prepared.own.startswith("every frame")


def test_use_this_model_hands_a_tracking_model_to_the_fitter_that_asked_and_the_other_half_to_its_second():
    pytest.importorskip("PySide6")
    from types import SimpleNamespace

    from smappy.gui.app import ControlWindow as MainWindow
    from smappy.plugins import fit_tracks_net
    from smappy.plugins.fit_tracks_net import NetTrackFitSettings
    set_into, pinned = [], []
    window = SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *a: None),
                             _use_model_in=lambda *a: pinned.append(a[:2]),
                             _training_asker=(NetTrackFitSettings(), set_into.append))
    tracking = {"/jobs/K_main/model.safetensors", "/jobs/K_other/model.safetensors"}
    old = fit_tracks_net.tracking_model_problem
    fit_tracks_net.tracking_model_problem = lambda p: None if p in tracking else "no offsets"
    try:
        MainWindow.use_decode_model(window, "/jobs/K_main/model.safetensors")
        MainWindow.use_decode_model(window, "/jobs/K_other/model.safetensors")
        assert set_into == [{"model.path": "/jobs/K_main/model.safetensors"},
                            {"model.path_2": "/jobs/K_other/model.safetensors"}]
        # a DECODE model is no tracking fitter's: the pinned DECODE fitter gets it
        MainWindow.use_decode_model(window, "/jobs/D/model.safetensors")
        assert pinned == [("Localize/DECODE", "model.path")]
        # nobody asked: the pinned tracking fitter
        window._training_asker = None
        MainWindow.use_decode_model(window, "/jobs/K_main/model.safetensors")
        assert pinned[-1] == ("Localize/Track fit network", "model.path")
    finally:
        fit_tracks_net.tracking_model_problem = old
