"""Acquisitions of the 4Pi's own software: one OME-TIFF per recording and a metadata.json beside them."""
import json

import numpy as np
import pytest
import tifffile

from smappy import fourpi
from smappy.calibrate.fourpi_beads import FourPiBeadSettings, scan_beads, scan_step_nm
from smappy.calibrate.input import (
    discover_acquisitions,
    is_fourpi_scan,
    read_bead_stacks,
)
from smappy.channels import fourpi_layout, from_corners
from smappy.io import fourpi_capture
from smappy.io.tiff import open_stack, resolve_camera

#: the Vienna 4Pi's chip as its software records it (capture-instrument.yaml)
VIENNA = [(74, 0), (332, 0), (1518, 0), (1775, 0)]


def write_capture(folder, frames, quadrants, size=168, roi=(0, 1004), lasers=(642,), cycles=1,
                  upper_open=True, step_um=0.02, incomplete=(), camera_id="S/N: 501542", lower_modes=None,
                  filters=None, swept=False):
    """A folder as the 4Pi software writes it: ``frames`` (steps, h, w) written once per laser and
    cycle, a recording a file, the record's read-back z 31 nm above its targets with some scatter, as
    the instrument's are.  ``lower_modes``: the lower mirror's modes ({Noll: nm}), flat if None; the
    upper mirror is always set, so a shut upper arm is seen to be passed over.  ``filters``: {laser:
    filter}, 676/37 for all if None; ``swept``: a mirror mode swept from recording to recording."""
    folder.mkdir(parents=True, exist_ok=True)
    n, h, w = frames.shape
    rng = np.random.default_rng(0)
    targets = 54.0 + (np.arange(n) - n // 2) * step_um
    recordings, index = {}, 0
    for cycle in range(cycles):
        for laser in lasers:
            for step in range(n):
                name = f"beads_{laser}_{cycle:05d}_{step:05d}.ome.tif"
                tifffile.imwrite(folder / name, frames[step], ome=True)
                recordings[name] = {"file": name, "index": index, "cycle": cycle, "step": step, "laser": laser,
                                    "dm_point": {"mode": 6, "amp": step} if swept else None, "z_target_um": float(targets[step]),
                                    "z_actual_um": float(targets[step] + 0.031 + rng.normal(0, 0.006)),
                                    "frames_written": 1, "complete": name not in incomplete}
                index += 1
    record = {
        "run": {"name": "beads", "start_local": "2026-12-14T15:58:51.165199+01:00", "software": {"package": "fourpi", "version": "0.0.1"}},
        "acquisition": {"frames_per_recording": 1, "number_of_steps": n, "step_size_um": step_um,
                        "exposure_ms": 100.0, "lasers": list(lasers),
                        "camera_roi": {"x": roi[0], "y": roi[1], "width": w, "height": h}},
        "z": {"active": True, "n_steps": n, "step_um": step_um, "targets_um": targets.tolist()},
        "devices": {
            "camera": {"label": "Camera", "camera_id": camera_id, "camera_name": "C15440-20UP"},
            "lasers": {str(laser): {"wavelength_nm": laser, "filter_name": (filters or {}).get(laser, "676/37"),
                                       "aotf": {"transmission_percent": 5.0}} for laser in lasers},
            "filter_wheel": {"serial": "00000695", "filter_at_start": "685/70"},
            "shutters": {"devices": ["shutter_4pi_lower", "shutter_4pi_upper"],
                         "commanded_at_start": {"shutter_4pi_lower": True, "shutter_4pi_upper": upper_open}}},
        "instrument": {"pixel_size_um": 0.129,
                       "quadrants": [{"channel": c + 1, "x": x, "y": y, "width": size, "height": size,
                                      "flip_x": c >= 2, "flip_y": False}
                                     for c, (x, y) in enumerate(quadrants)]},
        "recordings": recordings,
        "panel": {"at_start": {"dm": {"mirrors": {
            "lower": ({"state": "Modes", "modes_nm": {str(j): v for j, v in lower_modes.items()}}
                      if lower_modes else {"state": "Flat"}),
            "upper": {"state": "Modes", "modes_nm": {"6": 16.1, "11": -32.1}}}},
            "dm_changes_during_run": []}},
    }
    (folder / "metadata.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def _blank(n=6, shape=(200, 2048)):
    return np.stack([np.full(shape, 100 + k, np.uint16) for k in range(n)])


def test_any_file_of_a_scan_or_its_folder_opens_that_scan_in_step_order(tmp_path):
    folder = write_capture(tmp_path / "beads001", _blank(12), VIENNA, cycles=2)
    for path in (folder, folder / "beads_642_00000_00007.ome.tif"):
        source = open_stack(path)
        assert source.n_frames == 12
        assert [f.name for f in source.files] == [f"beads_642_00000_{k:05d}.ome.tif" for k in range(12)]
        assert source.frame(9)[0, 0] == 109
    # each cycle of a z scan is a stack of its own, as a bead scan's repeats are
    second = open_stack(folder / "beads_642_00001_00003.ome.tif")
    assert second.files[0].name == "beads_642_00001_00000.ome.tif"
    assert discover_acquisitions([folder]) == [folder / "beads_642_00000_00000.ome.tif",
                                               folder / "beads_642_00001_00000.ome.tif"]


def test_each_laser_is_its_own_stack_and_a_recording_not_written_whole_is_left_out(tmp_path):
    folder = write_capture(tmp_path / "beads001", _blank(5), VIENNA, lasers=(560, 642),
                           incomplete=("beads_642_00000_00004.ome.tif",))
    assert len(open_stack(folder / "beads_560_00000_00002.ome.tif").files) == 5
    assert [f.name for f in open_stack(folder / "beads_642_00000_00001.ome.tif").files] == \
        [f"beads_642_00000_{k:05d}.ome.tif" for k in range(4)]


def test_a_folder_without_the_softwares_record_is_an_ordinary_ome_series(tmp_path):
    folder = write_capture(tmp_path / "beads001", _blank(4), VIENNA)
    (folder / "metadata.json").write_text(json.dumps({"run": {"software": {"package": "other"}}}))
    assert not fourpi_capture.is_capture(folder)
    assert not hasattr(open_stack(folder), "recorded_layout")


def test_the_camera_and_the_microscope_are_recognised_with_the_emission_of_the_runs_filter(tmp_path):
    folder = write_capture(tmp_path / "beads001", _blank(4), VIENNA)
    resolved = resolve_camera(open_stack(folder))
    camera = resolved.camera_metadata()
    assert resolved.camera.name == "4Pi Vienna Fusion BT"
    assert (camera.conversion, camera.offset, camera.pixelsize_um) == (0.24, 100.0, 0.129)
    assert camera.roi_offset == (0, 1004)
    assert resolved.microscope.name == "4Pi Vienna"
    assert resolved.microscope.values["NA"] == 1.35
    # the run moved the wheel to its laser's filter: 676/37, not the 685/70 it stood at
    assert resolved.microscope.values["wavelength_nm"] == 676.0


def test_each_lasers_scan_of_one_run_has_its_own_filters_emission(tmp_path):
    folder = write_capture(tmp_path / "beads001", _blank(4), VIENNA, lasers=(560, 642),
                           filters={560: "600/37", 642: "676/37"})
    for laser, emission in ((560, 600.0), (642, 676.0)):
        found = resolve_camera(open_stack(folder / f"beads_{laser}_00000_00000.ome.tif")).microscope
        assert found.values["wavelength_nm"] == emission
        assert found.state_names()["laser"] == str(laser)


def test_the_day_the_planes_and_what_kind_of_acquisition_it_is_are_read_as_micro_managers(tmp_path):
    import datetime

    from smappy.calibrate.input import acquisition_kind
    from smappy.calibrate.molecule_stack import frame_z_um, stage_z_um
    from smappy.frametags import FrameTags
    from smappy.io.tiff import camera_tags
    from smappy.microscope_db import acquisition_date
    folder = write_capture(tmp_path / "beads001", _blank(6), VIENNA)
    source = open_stack(folder)
    assert acquisition_date(camera_tags(source)) == datetime.date(2026, 12, 14)
    assert acquisition_kind(folder) == ("stack", 6)
    source.tags = FrameTags()
    assert sum(len(block) for _, block in source.frames(chunk=4)) == 6
    targets = 54.0 + (np.arange(6) - 3) * 0.02
    assert np.allclose(stage_z_um(source, folder), targets)
    assert np.allclose(frame_z_um(folder), targets)
    assert np.allclose(source.tags.table()["ZReadBackUm"], targets + 0.031, atol=0.03)


def _entry_with(monkeypatch, change):
    """The shipped 4Pi Vienna changed by ``change(raw)``, as the manager saves it, in the database."""
    from smappy import microscope_db
    raw = microscope_db.database().get("4Pi Vienna").to_dict()
    change(raw)
    entry = microscope_db.Microscope.from_dict(raw)
    changed = microscope_db.MicroscopeDatabase([entry])
    monkeypatch.setattr(microscope_db, "database", lambda reload=False: changed)
    return entry


def test_the_channels_are_the_microscopes_and_a_correction_there_goes_before_the_files_record(tmp_path, monkeypatch):
    from smappy.calibrate.fourpi_beads import layout_warning, scan_layout
    folder = write_capture(tmp_path / "beads001", _blank(4), VIENNA)
    source = open_stack(folder)
    s = FourPiBeadSettings()
    camera = resolve_camera(source).camera_metadata()
    found = scan_layout(s, source, camera)
    assert found.name == "4Pi Vienna"
    assert found.regions == source.recorded_layout.regions == [(x, y, 168, 168) for x, y in VIENNA]
    assert found.flips == source.recorded_layout.flips == [(False, False)] * 2 + [(True, False)] * 2
    assert layout_warning(s, source, camera) is None
    # the record alone, where no entry says
    assert fourpi_layout(s.channels, None, (0, 1004), None, source.recorded_layout) is source.recorded_layout

    _entry_with(monkeypatch, lambda raw: raw["channels"]["4"].pop("mirror"))
    assert scan_layout(s, source, camera).flips[3] == (False, False)
    said = layout_warning(s, source, camera)
    assert "the mirroring of channel 4" in said and "rectangle" not in said
    s.channels.layout = "file"
    assert scan_layout(s, source, camera) is source.recorded_layout
    assert layout_warning(s, source, camera) is None      # chosen: nothing to say


def test_spline_4pi_takes_the_microscopes_channels_and_says_where_the_record_differs(tmp_path, monkeypatch):
    from smappy.plugins.fit_4pi import FourPiFit
    folder = write_capture(tmp_path / "beads001", _blank(4), VIENNA)
    fit = FourPiFit()
    s = fit.Settings()
    s.source.path = str(folder)
    assert fit.channel_layout(s).name == "4Pi Vienna" and fit.setup_problems(s) == []
    _entry_with(monkeypatch, lambda raw: raw["channels"]["1"].update(region=[80, 1004, 168, 168]))
    fit = FourPiFit()
    assert fit.channel_layout(s).regions[0] == (80, 0, 168, 168)
    assert "the rectangle of channel 1" in fit.setup_problems(s)[0]


def test_one_arm_shut_is_a_single_channel_bead_stack_with_the_step_set(tmp_path):
    folder = write_capture(tmp_path / "lower001", _blank(8), VIENNA, upper_open=False)
    assert not is_fourpi_scan(folder)
    stack, = read_bead_stacks(folder)
    assert stack.images.shape == (8, 200, 2048)
    # the set step, not the median of the scattered read-back
    assert float(stack.dz) == pytest.approx(20.0)


def test_one_arms_stack_runs_as_its_own_objective_sees_the_sample_move(tmp_path):
    """The stage raises the sample: away from the lower objective (as if that one were lowered), towards the
    upper.  Planes in the stage's order for both gave the lower arm's pupil as its twin, its astigmatism and
    spherical with the wrong sign (docs/4pi.md §38)."""
    lower, = read_bead_stacks(write_capture(tmp_path / "lower", _blank(8), VIENNA, upper_open=False))
    assert [int(lower.images[k][0, 0]) for k in range(8)] == [107 - k for k in range(8)]
    assert np.all(np.diff(lower.z_nm) > 0)
    folder = write_capture(tmp_path / "upper", _blank(8), VIENNA)
    record = json.loads((folder / "metadata.json").read_text())
    record["devices"]["shutters"]["commanded_at_start"]["shutter_4pi_lower"] = False
    (folder / "metadata.json").write_text(json.dumps(record))
    upper, = read_bead_stacks(folder)
    assert [int(upper.images[k][0, 0]) for k in range(8)] == [100 + k for k in range(8)]


def test_a_4pi_scans_z_is_the_samples_height_whichever_way_it_was_scanned(tmp_path):
    from smappy.calibrate.fourpi_beads import scan_z_nm
    up = write_capture(tmp_path / "up", _blank(5), VIENNA)
    assert np.allclose(scan_z_nm(up / "beads_642_00000_00000.ome.tif", 5), [-40, -20, 0, 20, 40])
    down = write_capture(tmp_path / "down", _blank(5), VIENNA, step_um=-0.02)
    assert np.allclose(scan_z_nm(down / "beads_642_00000_00000.ome.tif", 5), [40, 20, 0, -20, -40])


def test_a_4pi_model_learnt_with_z_upside_down_is_said_to_be(tmp_path):
    cal = fourpi.model_calibration()
    assert fourpi.direction_warning(cal) is None                        # closed form: not learnt
    cal.parameters = {"method": "uiPSF v2 4Pi bead model"}
    fourpi.save_fourpi_calibration(tmp_path / "old_4pi.h5", cal)
    assert "upside down" in fourpi.direction_warning(fourpi.load_fourpi_calibration(tmp_path / "old_4pi.h5"))
    cal.parameters[fourpi.HEIGHT] = True
    fourpi.save_fourpi_calibration(tmp_path / "new_4pi.h5", cal)
    assert fourpi.direction_warning(fourpi.load_fourpi_calibration(tmp_path / "new_4pi.h5")) is None


def test_both_arms_open_is_a_4pi_scan_and_refused_as_a_single_channel_stack(tmp_path):
    folder = write_capture(tmp_path / "interference001", _blank(8), VIENNA)
    assert is_fourpi_scan(folder) and is_fourpi_scan(folder / "beads_642_00000_00003.ome.tif")
    with pytest.raises(ValueError, match="4Pi mode"):
        read_bead_stacks(folder / "beads_642_00000_00000.ome.tif")


def test_the_stacks_page_shows_a_4pi_scan_whole_and_one_arm_shut_as_a_bead_stack(tmp_path):
    from smappy.calibrate.stack_browser import _fourpi_scan
    scan = _fourpi_scan(write_capture(tmp_path / "interference001", _blank(8), VIENNA) /
                        "beads_642_00000_00000.ome.tif")
    assert scan.images.shape == (8, 200, 2048)
    assert _fourpi_scan(write_capture(tmp_path / "lower001", _blank(8), VIENNA, upper_open=False)) is None


def test_a_4pi_scan_gives_its_beads_in_every_channel_and_its_z_with_nothing_typed(tmp_path):
    quadrants, size = [(4, 2), (54, 2), (104, 2), (154, 2)], 44
    layout = from_corners([x for x, _ in quadrants], [y for _, y in quadrants], size, size, flip_x=[0, 0, 1, 1])
    xy = np.array([[12.0, 12.0], [31.0, 14.0], [14.0, 31.0], [30.0, 30.0]])
    n, step_nm = 31, 20.0
    z = (np.arange(n) - (n - 1) // 2) * step_nm               # the stage raises the sample
    photons = fourpi.render_frames(fourpi.model_calibration(), layout, np.repeat(np.arange(n), len(xy)),
                                   np.tile(xy[:, 0], n), np.tile(xy[:, 1], n), np.repeat(z, len(xy)), 30000,
                                   phase0=0.4, n_frames=n, background=5, seed=0, frame_shape=(48, 200))
    adu = (photons / 0.24 + 100).astype(np.uint16)
    folder = write_capture(tmp_path / "interference001", adu, quadrants, size=size, roi=(0, 1004))
    assert scan_step_nm(folder / "beads_642_00000_00000.ome.tif") == pytest.approx(step_nm)
    camera = resolve_camera(open_stack(folder)).camera_metadata()
    beads, found, _ = scan_beads([folder], FourPiBeadSettings(roi_size=13), camera)
    assert beads.data.shape[:4] == (4, 4, n, 1)
    assert np.allclose(beads.z_nm, z)
    assert found.regions == [(x, y, size, size) for x, y in quadrants]


LOWER = {6: -46.8, 11: 11.2, 7: 1.0}


def _scope(folder):
    return resolve_camera(open_stack(folder)).camera_metadata().microscope


def test_the_arms_and_the_mirrors_are_devices_of_the_microscope(tmp_path):
    both = _scope(write_capture(tmp_path / "both", _blank(4), VIENNA, lower_modes=LOWER))
    assert both["states"]["arms"] == "both" and both["values"]["modality"] == "4Pi"
    assert both["states"]["lower mirror"] == "Z6 -47 Z11 +11 ..."
    assert both["modes"]["lower mirror"]["nm"] == {"6": -46.8, "7": 1.0, "11": 11.2}
    assert both["modes"]["upper mirror"]["nm"] == {"6": 16.1, "11": -32.1}
    assert {"arms", "lower mirror", "upper mirror", "filter wheel"} == set(both["followed"])
    lower = _scope(write_capture(tmp_path / "lower", _blank(4), VIENNA, upper_open=False))
    assert lower["states"]["arms"] == "lower" and lower["states"]["lower mirror"] == "flat"
    assert lower["states"]["upper mirror"] is None        # shut: its light never reached the camera


def test_a_correction_named_in_the_entry_is_seen_by_its_name(tmp_path, monkeypatch):
    _entry_with(monkeypatch, lambda raw: raw["devices"]["lower mirror"]["states"].update(
        corrected="Z6 -46.8 Z11 +11.2"))
    assert _scope(write_capture(tmp_path / "a", _blank(4), VIENNA, lower_modes=LOWER))["states"][
        "lower mirror"] == "corrected"                    # Noll 7 at 1 nm is within the tolerance
    assert _scope(write_capture(tmp_path / "b", _blank(4), VIENNA, lower_modes={6: -40.0}))["states"][
        "lower mirror"] == "Z6 -40"


def test_auto_takes_the_calibration_of_the_same_arms_and_mirrors_only(tmp_path):
    """Before they were devices, a lower arm's calibration and an upper's, or one with the mirror flat
    and one corrected, were all *auto*'s for any movie of this microscope."""
    from smappy.calibration_list import Entry, matches
    flat = _scope(write_capture(tmp_path / "flat", _blank(4), VIENNA, upper_open=False))
    near = _scope(write_capture(tmp_path / "near", _blank(4), VIENNA, upper_open=False, lower_modes={7: 1.5}))
    corrected = _scope(write_capture(tmp_path / "corrected", _blank(4), VIENNA, upper_open=False, lower_modes=LOWER))
    both = _scope(write_capture(tmp_path / "both", _blank(4), VIENNA))
    beads = Entry("flat_3dcal.h5", microscope=json.loads(json.dumps(flat)))      # as the list's file keeps it
    assert matches(beads, flat, None, False) and matches(beads, near, None, False)
    assert not matches(beads, corrected, None, False)
    assert not matches(beads, both, None, False)


def test_a_mirror_moved_or_swept_during_the_run_equals_no_setting(tmp_path):
    from smappy.microscope_db import device_differences
    folder = write_capture(tmp_path / "moved", _blank(6), VIENNA)
    record = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    # logged only at the run's end, after the snapshot at its start was taken
    record["panel"]["at_end"] = {"dm_changes_during_run": [{"event": "sending", "first_affected_index": 3}]}
    (folder / "metadata.json").write_text(json.dumps(record), encoding="utf-8")
    moved = _scope(folder)
    assert moved["states"]["lower mirror"] == "changed during the run"
    assert moved["modes"]["lower mirror"]["nm"] is None
    assert [d[0] for d in device_differences(moved, moved)] == ["lower mirror", "upper mirror"]
    swept = _scope(write_capture(tmp_path / "swept", _blank(6), VIENNA, swept=True))
    assert swept["states"]["lower mirror"] == "swept during the run"


def _saved_spline(path):
    from smappy.io.calibration import SplineCalibration, save_spline_calibration
    n = 6
    coeff = np.zeros((64, n, n, n), np.float32)
    coeff[0] = 1.0 / n ** 2
    save_spline_calibration(path, SplineCalibration(coeff=coeff, dz=50.0, z0=n / 2, x0=n / 2, em_on=False))
    return path


def test_a_saved_calibration_keeps_how_its_stacks_were_taken_and_a_fit_of_others_is_warned(tmp_path):
    from smappy.calibrate.psf_run import keep_conditions
    from smappy.io.calibration import recorded_microscope
    from smappy.plugins.fit import SplineFit
    flat = write_capture(tmp_path / "lower001", _blank(4), VIENNA, upper_open=False)
    corrected = write_capture(tmp_path / "lower_corrected001", _blank(4), VIENNA, upper_open=False, lower_modes=LOWER)
    camera = resolve_camera(open_stack(flat)).camera_metadata()
    path = _saved_spline(tmp_path / "flat_3dcal.h5")
    assert keep_conditions(path, [flat], camera) is None
    assert recorded_microscope(path)["states"]["lower mirror"] == "flat"
    fit = SplineFit()
    s = fit.Settings()
    s.model.calibration, s.source.path = str(path), str(flat)
    assert fit.calibration_problems(s) == []
    with pytest.warns(UserWarning) as said:
        s.model.model(resolve_camera(open_stack(corrected)).camera_metadata())
    assert any("lower mirror" in str(w.message) for w in said)
    s.source.path = str(corrected)
    problem, = SplineFit().calibration_problems(s)
    assert "lower mirror: flat for the beads" in problem and "Z6 +0 -> -47 nm" in problem
    assert "Z7" not in problem and "upper" not in problem        # within the tolerance; shut in both
    # stacks taken with different settings: no one state to compare with, and it is said
    mixed = _saved_spline(tmp_path / "mixed_3dcal.h5")
    assert "lower mirror" in keep_conditions(mixed, [flat, corrected], camera)
    kept = recorded_microscope(mixed)
    assert kept["states"]["lower mirror"] is None and kept["states"]["arms"] == "lower"


def test_a_4pi_model_keeps_them_too_and_spline_4pi_compares(tmp_path):
    from smappy.calibrate.psf_run import keep_conditions
    from smappy.fourpi import load_fourpi_calibration, save_fourpi_calibration
    from smappy.plugins.fit_4pi import FourPiFit
    beads = write_capture(tmp_path / "beads", _blank(4), VIENNA, lower_modes=LOWER)
    movie = write_capture(tmp_path / "movie", _blank(4), VIENNA)
    path = tmp_path / "beads_4pi.h5"
    save_fourpi_calibration(path, fourpi.model_calibration())
    keep_conditions(path, [beads], resolve_camera(open_stack(beads)).camera_metadata())
    assert load_fourpi_calibration(path).parameters["microscope"]["states"]["arms"] == "both"
    fit = FourPiFit()
    s = fit.Settings()
    s.model.calibration, s.source.path = str(path), str(movie)
    with pytest.warns(UserWarning, match="lower mirror"):
        fit.model(s, resolve_camera(open_stack(movie)).camera_metadata())
    assert "lower mirror" in fit.calibration_problems(s)[0]
    assert "lower mirror" in fit.describe(None, s).notice.text


# ---------------------------------------------------------------- the beads of a scan, and the form

def _spots(beads, size=120, noise=1.0, haze=0.0, seed=0):
    """A summed scan of Gaussian beads (x, y, peak) on noise and a slope of haze."""
    y, x = np.mgrid[:size, :size]
    image = np.random.default_rng(seed).normal(100, noise, (size, size)) + haze * x / size
    for bx, by, peak in beads:
        image += peak * np.exp(-((x - bx) ** 2 + (y - by) ** 2) / (2 * 2.0 ** 2))
    return image


def _kept(image, threshold=0.05):
    from smappy.calibrate.fourpi_beads import NEIGHBOUR_LIGHT, find_spots
    xy, light = find_spots(image, threshold, 21)
    return sorted(tuple(int(v) for v in np.rint(p)) for p in xy[light <= NEIGHBOUR_LIGHT])


def test_a_very_bright_bead_does_not_hide_the_others_and_its_diffraction_spots_are_no_beads():
    beads = [(30, 30, 5000), (90, 30, 500), (30, 90, 400)]
    orders = [(30 + 22, 30, 100), (30, 30 + 22, 100)]                 # 2 % of it, 100 times the noise
    assert _kept(_spots(beads + orders)) == [(30, 30), (30, 90), (90, 30)]


def test_noise_is_no_bead_in_a_scan_of_dim_beads_nor_does_haze_hide_one():
    assert _kept(_spots([(60, 60, 12)]), threshold=0.01) == [(60, 60)]
    assert _kept(_spots([(30, 60, 1000), (90, 60, 200)], haze=200)) == [(30, 60), (90, 60)]


def test_a_neighbour_costs_a_bead_its_place_by_the_light_it_puts_into_the_box():
    """A faint one just outside the box nothing; of a pair 18 px apart the dimmer goes and the brighter
    stays; a faint one inside the box counts."""
    assert (30, 30) in _kept(_spots([(30, 30, 1000), (50, 30, 280)]))
    assert _kept(_spots([(30, 60, 450), (48, 60, 1000)])) == [(48, 60)]
    assert (30, 30) not in _kept(_spots([(30, 30, 1000), (41, 30, 300)]))


def test_the_mirror_steps_are_shown_only_for_a_scan_that_has_them(tmp_path):
    import h5py
    from smappy.calibrate.fourpi_beads import fourpi_shown, scan_facts
    folder = write_capture(tmp_path / "interference001", _blank(8), VIENNA)
    assert scan_facts([folder]) == {"step": "20 nm (from the scan)", "phases": 1}
    quadrants = tmp_path / "bead.mat"
    with h5py.File(quadrants, "w") as f:
        for c in range(4):
            f[f"qd{c + 1}"] = np.zeros((5, 3, 8, 8), np.uint16)
    facts = scan_facts([quadrants])                                   # no Z Positions.txt beside it
    assert facts == {"step": "no record: type it", "phases": 3}
    assert not fourpi_shown(FourPiBeadSettings())["mirror_steps"]
    assert fourpi_shown(FourPiBeadSettings(), phases=3)["mirror_steps"]


def test_the_window_shows_the_z_step_of_the_scan_on_auto_and_saves_it_as_0(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from smappy.calibrate.psf_window import PSFCalibrationWindow
    QApplication.instance() or QApplication([])
    folder = write_capture(tmp_path / "interference001", _blank(8), VIENNA)
    window = PSFCalibrationWindow([])
    window.show()
    window.add_paths([str(folder)])                                   # turns the window to the 4Pi mode
    form = window.fourpi_form
    step = form.fields["z_step_nm"]
    assert step.auto.isChecked() and step.widget.text() == "20 nm (from the scan)"
    assert form.value().z_step_nm == 0.0 and form.value() == FourPiBeadSettings()
    assert not form.fields["mirror_steps"].isVisibleTo(window)
    form.set(FourPiBeadSettings(z_step_nm=25.0))
    assert not step.auto.isChecked() and form.value().z_step_nm == 25.0
    form.set(FourPiBeadSettings(z_step_nm=0.0))                       # a file saved with 0
    assert step.auto.isChecked() and step.widget.text() == "20 nm (from the scan)"
    step.auto.setChecked(False)                                       # typed over from the number shown
    assert form.value().z_step_nm == 20.0
    window.close()


def test_chosen_frames_of_a_tiff_are_read_in_one_pass(tmp_path, monkeypatch):
    """In situ cuts molecules from thousands of frames of one movie: opening it once, not once a frame."""
    import tifffile
    from smappy.io.tiff import open_stack
    frames = np.arange(12 * 8 * 9, dtype=np.uint16).reshape(12, 8, 9)
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, frames, photometric="minisblack")
    source = open_stack(path)
    opened = []
    real = tifffile.TiffFile
    monkeypatch.setattr(tifffile, "TiffFile", lambda *a, **k: opened.append(1) or real(*a, **k))
    got = dict(source.frames_at([9, 2, 2, 11]))
    assert list(got) == [2, 9, 11] and all(np.array_equal(got[k], frames[k]) for k in got)
    assert len(opened) == 1
