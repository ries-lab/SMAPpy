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
                  upper_open=True, step_um=0.02, incomplete=(), camera_id="S/N: 501542", lower_modes=None):
    """A folder as the 4Pi software writes it: ``frames`` (steps, h, w) written once per laser and
    cycle, a recording a file, the record's read-back z 31 nm above its targets with some scatter, as
    the instrument's are.  ``lower_modes``: the lower mirror's modes ({Noll: nm}), flat if None; the
    upper mirror is always set, so a shut upper arm is seen to be passed over."""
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
                                    "dm_point": None, "z_target_um": float(targets[step]),
                                    "z_actual_um": float(targets[step] + 0.031 + rng.normal(0, 0.006)),
                                    "frames_written": 1, "complete": name not in incomplete}
                index += 1
    record = {
        "run": {"name": "beads", "software": {"package": "fourpi", "version": "0.0.1"}},
        "acquisition": {"frames_per_recording": 1, "number_of_steps": n, "step_size_um": step_um,
                        "exposure_ms": 100.0, "lasers": list(lasers),
                        "camera_roi": {"x": roi[0], "y": roi[1], "width": w, "height": h}},
        "z": {"active": True, "n_steps": n, "step_um": step_um, "targets_um": targets.tolist()},
        "devices": {
            "camera": {"label": "Camera", "camera_id": camera_id, "camera_name": "C15440-20UP"},
            "lasers": {str(laser): {"wavelength_nm": laser, "filter_name": "676/37"} for laser in lasers},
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
    assert not hasattr(open_stack(folder), "layout")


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


def test_the_channels_are_the_records_own_and_the_microscopes_put_on_its_roi_are_the_same(tmp_path):
    folder = write_capture(tmp_path / "beads001", _blank(4), VIENNA)
    source = open_stack(folder)
    own = fourpi_layout(FourPiBeadSettings().channels, source.layout)
    assert own.regions == [(x, y, 168, 168) for x, y in VIENNA]
    assert own.flips == [(False, False), (False, False), (True, False), (True, False)]
    from smappy.microscope_db import database
    assert database().get("4Pi Vienna").channel_layout().on_camera((0, 1004)).regions == own.regions


def test_one_arm_shut_is_a_single_channel_bead_stack_with_the_step_set(tmp_path):
    folder = write_capture(tmp_path / "lower001", _blank(8), VIENNA, upper_open=False)
    assert not is_fourpi_scan(folder)
    stack, = read_bead_stacks(folder)
    assert stack.images.shape == (8, 200, 2048)
    # the set step, not the median of the scattered read-back
    assert float(stack.dz) == pytest.approx(20.0)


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
    z = -(np.arange(n) - (n - 1) // 2) * step_nm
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


def test_a_calibration_keeps_its_beads_mirrors_and_a_fit_of_a_movie_with_others_is_warned(tmp_path):
    """A pupil learnt from beads holds what the mirrors applied: a calibration keeps the mirrors of
    its stacks' arms (a shut arm's left out), and Spline 3D and Spline 4Pi name what differs in a
    movie taken with others, and nothing for the same."""
    import h5py

    from smappy.plugins.fit import SplineFit
    from smappy.plugins.fit_4pi import FourPiFit
    flat = write_capture(tmp_path / "lower001", _blank(4), VIENNA, upper_open=False)
    corrected = write_capture(tmp_path / "lower_corrected001", _blank(4), VIENNA, upper_open=False,
                              lower_modes={6: -46.8, 11: 11.2, 7: 1.0})
    both = write_capture(tmp_path / "interference001", _blank(4), VIENNA, lower_modes={6: -46.8, 11: 11.2})
    calibration = tmp_path / "flat_3dcal.h5"
    h5py.File(calibration, "w").close()
    assert fourpi_capture.keep_mirrors(calibration, [flat]) == {"lower": {}}
    assert fourpi_capture.calibrated_mirrors(calibration) == {"lower": {}}
    fit = SplineFit()
    s = fit.Settings()
    s.model.calibration = str(calibration)
    s.source.path = str(flat / "beads_642_00000_00000.ome.tif")
    assert fit.mirror_problem(s) is None
    s.source.path = str(corrected)
    said = fit.mirror_problem(s)
    assert "lower: flat in the calibration, set here" in said and "Noll 6 +0 -> -47 nm" in said
    assert "Noll 7" not in said                       # within the tolerance: the same setting
    assert "upper" not in said                        # shut in both
    four = tmp_path / "both_4pi.h5"
    h5py.File(four, "w").close()
    kept = fourpi_capture.keep_mirrors(four, [both])
    assert set(kept) == {"lower", "upper"} and kept["upper"] == {6: 16.1, 11: -32.1}
    fit4 = FourPiFit()
    s4 = fit4.Settings()
    s4.model.calibration, s4.source.path = str(four), str(both)
    assert fit4.mirror_problem(s4) is None
    s4.source.path = str(flat)                         # its upper arm shut: only the lower is compared
    assert "lower: set in the calibration, flat here" in fit4.mirror_problem(s4)
    # stacks of different settings keep nothing: there is no one state to compare with
    mixed = tmp_path / "mixed_3dcal.h5"
    h5py.File(mixed, "w").close()
    assert fourpi_capture.keep_mirrors(mixed, [flat, corrected]) is None
    assert fourpi_capture.calibrated_mirrors(mixed) is None


def test_a_mirror_change_logged_only_at_the_runs_end_counts_as_changed(tmp_path):
    folder = write_capture(tmp_path / "beads001", _blank(6), VIENNA)
    record = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    assert "changed" not in fourpi_capture.mirrors(record)
    record["panel"]["at_end"] = {"dm_changes_during_run": [{"event": "sending", "first_affected_index": 3}]}
    assert fourpi_capture.mirrors(record)["changed"] is True
