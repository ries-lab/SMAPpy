"""*Scanned beam calibration* (`plugins/scanned_beam.py`), its reader (`calibrate/scanned.py`) and its window
(`calibrate/scanned_window.py`): what a scan's metadata says, what the form shows and holds per pattern, a scan
fitted, saved and opened again, and the window's *Fit* and *Hold this beam in the others*."""
import json
import time

import numpy as np
import pytest

from smappy.calibrate.scanned import (describe_scan, pattern_of, pattern_rotation, read_scan, scan_step, slm_label,
                                      stage_z)
from smappy.plugins.scanned_beam import ScannedBeamCalibration, ScannedBeamSettings

STEP_V = (50.0 / 1324.0, 50.0 / 1907.0)          # 50 nm in x and y through the PhaseFLUX's scanner


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def write_scan(path, stack, z_nm, label="1Dz29px", active="1", slm="001368904"):
    """``stack`` as the PhaseFLUX writes it: a Micro-Manager TIFF, each page's metadata its scan step in
    volts, its SLM (its serial ``slm``, which names the microscope: "" another's) and its stage z."""
    import tifffile
    with tifffile.TiffWriter(str(path)) as w:
        for plane, z in zip(stack, z_nm):
            md = {"Confocal-StepX": f"{STEP_V[0]:.6f}", "Confocal-StepY": f"{STEP_V[1]:.6f}",
                  "KopinSLM-Active": active, "KopinSLM-Label": label, "Event": json.dumps({"z_pos": z / 1000.0})}
            if slm:
                md["KopinSLM-Device"] = slm
            w.write(np.asarray(plane, np.uint16), extratags=[(51123, "s", 0, json.dumps(md), True)])
    return path


def test_the_pattern_is_read_from_the_slm_label_and_a_bypass_names_wins():
    assert pattern_of("1Dz29px") == "top-hat"
    assert pattern_of("1Dx") == pattern_of("1Dy") == "half-moon"
    assert pattern_of("1Dz29px", "20261202_BypassGauss_007.tif") == "none"
    assert pattern_of("1Dx", "bead2_gauss_open.tif") == "none"
    assert pattern_of("off") == pattern_of("") == "none"
    assert pattern_rotation("1Dy") == 90.0 and pattern_rotation("1Dx") == 0.0


def test_the_step_the_planes_and_the_slm_come_from_the_frames_metadata():
    frame = {"Confocal-StepX": "0.04", "Confocal-StepY": "0.02", "KopinSLM-Active": "0", "KopinSLM-Label": "1Dx",
             "Event": '{"z_pos": -0.3}'}
    assert scan_step(frame, (1000.0, 2000.0)) == pytest.approx((40.0, 40.0))
    assert scan_step({}, (1000.0, 2000.0)) is None
    assert stage_z([frame, dict(frame, Event={"z_pos": 0.1})]) == pytest.approx([-300.0, 100.0])
    assert stage_z([{}]) is None
    assert slm_label(frame) == "off" and slm_label({}) == ""


def test_a_written_scan_reads_back_with_its_step_z_and_pattern(tmp_path):
    z = np.arange(-400.0, 401.0, 200.0)
    path = write_scan(tmp_path / "scan.tif", np.ones((5, 7, 9)), z, label="1Dy")
    seen = describe_scan(path, (1324.0, 1907.0))
    assert seen["planes"] == 5 and seen["shape"] == (7, 9)
    assert seen["step_nm"] == pytest.approx((50.0, 50.0), abs=0.01)
    assert seen["pattern"] == "half-moon" and seen["slm"] == "1Dy"
    scan = read_scan(path, (1324.0, 1907.0))
    assert scan.z_nm == pytest.approx(z)
    typed = read_scan(path, (1324.0, 1907.0), step_nm=30.0, z_step_nm=100.0)
    assert typed.step_nm == (30.0, 30.0) and typed.z_nm == pytest.approx([-200, -100, 0, 100, 200])


def test_the_form_shows_only_the_patterns_own_fields_and_what_an_empty_one_starts_from(tmp_path):
    path = write_scan(tmp_path / "scan.tif", np.ones((3, 7, 7)), [-200.0, 0.0, 200.0], label="1Dy")
    state = ScannedBeamCalibration().describe(None, ScannedBeamSettings(path=str(path)))
    assert state.shown["mask"] and state.shown["mask.offset"] and state.shown["mask.rotation_deg"]
    assert not state.shown["mask.radius"] and not state.shown["mask.centre_x"] and not state.shown["mask.charge"]
    assert state.hints["mask.rotation_deg"] == "learnt, from 90"
    assert state.titles["mask"] == "pattern: half-moon, all learnt"
    assert "pattern: half-moon" in state.notice.text
    gauss = ScannedBeamCalibration().describe(None, ScannedBeamSettings(path=str(path), pattern="none"))
    assert not gauss.shown["mask"]
    over = ScannedBeamCalibration().describe(None, ScannedBeamSettings())
    assert over.shown["beam.fill_width"] and not over.shown["beam.fall_off"]


def test_a_typed_value_is_held_and_auto_holds_a_half_moons_light_linear():
    pytest.importorskip("torch")
    from smappy.plugins.scanned_beam import scan_options
    s = ScannedBeamSettings(pattern="half-moon", microscope="PhaseFLUX")
    s.beam.na, s.beam.iris_x = 1.21, 0.0
    s.mask.step, s.mask.radius = 1.0, 0.6             # a radius is no half-moon's: not held
    options = scan_options(s, "1Dy")
    assert options.fixed == {"na": 1.21, "iris_centre": [0.0, None], "ellipticity_deg": 0.0, "mask_alpha": 1.0}
    assert options.mask_rotation_deg == 90.0 and options.polarisation == "linear"
    s = ScannedBeamSettings(pattern="vortex", microscope="PhaseFLUX")
    s.beam.iris, s.beam.polarisation, s.mask.charge = "overfilled", "circular -", -1
    s.detector.offset = False
    options = scan_options(s)
    assert options.fill == "flat" and options.mask_charge == -1
    assert options.fixed["ellipticity_deg"] == -45.0 and options.fixed["iris_centre"] == [0.0, 0.0]
    assert options.fixed["detector_offset_nm"] == [0.0, 0.0]


def test_beam_from_holds_another_fits_beam_and_greys_its_fields(tmp_path):
    pytest.importorskip("torch")
    from smappy.plugins.scanned_beam import scan_options
    row = {"modes": "5-6", "phase": {"astig 45": 0.1, "astig 0": -0.2}, "na": 1.0, "iris_centre": [0.01, 0.02],
           "fill_mode": "gauss", "fill": 0.9, "fill_centre": [0.0, 0.1], "iris_z_mm": 45.0, "iris": True}
    saved = tmp_path / "gauss_beam.json"
    saved.write_text(json.dumps({"result": row}))
    s = ScannedBeamSettings(pattern="top-hat")
    s.beam.beam_from, s.beam.na = str(saved), 1.3      # the typed NA gives way to the beam's
    options = scan_options(s)
    assert options.modes == (5, 6) and options.fixed["na"] == 1.0 and options.fixed["phase"] == [0.1, -0.2]
    assert options.fixed["fill"] == 0.9 and options.fixed["fill_centre"] == [0.0, 0.1]
    state = ScannedBeamCalibration().describe(None, s)
    assert state.active["beam.na"] is False and state.hints["beam.na"] == "held, 1.000"
    assert state.titles["beam"] == "beam: from gauss_beam.json"


def test_a_vortex_retarders_typed_values_are_held_and_its_fields_shown_only_with_a_plate():
    pytest.importorskip("torch")
    from smappy.plugins.scanned_beam import scan_options
    s = ScannedBeamSettings(pattern="none")
    assert scan_options(s).retarder == 0
    state = ScannedBeamCalibration().describe(None, s)
    assert not state.shown["retarder.rotation_deg"] and "retarder" not in state.titles
    s.retarder.plate, s.retarder.rotation_deg, s.retarder.centre_x = "m = 2", 30.0, 0.02
    options = scan_options(s)
    assert options.retarder == 2 and options.retarder_rotation_deg == 30.0
    assert options.fixed["retarder_rotation_deg"] == 30.0 and options.fixed["retarder_centre"] == [0.02, None]
    assert "retarder_retardance" not in options.fixed
    state = ScannedBeamCalibration().describe(None, s)
    assert state.shown["retarder.retardance"] and state.hints["retarder.retardance"] == "learnt, from 0.5"
    assert state.titles["retarder"] == "vortex retarder: m = 2, linear in, 2 held"
    assert not options.retarder_hwp and state.shown["retarder.setup"]
    s.retarder.setup = "circular + HWP"
    assert scan_options(s).retarder_hwp
    assert ScannedBeamCalibration().describe(None, s).titles["retarder"].startswith(
        "vortex retarder: m = 2, circular in, HWP after")


def test_a_filled_zero_behind_a_half_wave_plate_is_warned_about_and_azimuthal_light_is_not_asked_for():
    from smappy.plugins.scanned_beam import judge
    row = {"half_deviance": 100.0, "pixels": 625, "xyz": [0.0, 0.0, 0.0], "zero_fill": 0.12,
           "retarder": {"order": 1, "hwp_after": True}}
    assert any("filled to 12%" in w for w in judge(row))
    row["zero_fill"] = 0.01
    assert judge(row) == []


def test_the_report_names_the_settings_changed_from_the_defaults_by_their_labels():
    from smappy.plugins.scanned_beam import changed_settings
    s = ScannedBeamSettings(path="elsewhere.tif", save=False)
    assert changed_settings(s) == []
    s.objective.bead_nm, s.mask.step, s.excitation_nm = 80.0, 1.0, 561.0
    assert changed_settings(s) == [("excitation (nm)", "561.0"), ("objective › bead diameter (nm)", "80.0"),
                                   ("pattern › phase step (π)", "1.0")]


def test_the_log_goes_to_the_configuration_directory_or_the_folder_given_and_hashes_only_the_fit(tmp_path):
    from smappy.config import config_dir
    from smappy.plugins.scanned_beam import log_path, settings_hash
    s = ScannedBeamSettings(path="a.tif")
    assert log_path(s) == config_dir() / "scanned_beam_log.jsonl"
    s.log = str(tmp_path / "lab")
    assert log_path(s) == tmp_path / "lab" / "scanned_beam_log.jsonl"
    other = ScannedBeamSettings(path="b.tif", save=False, report=False)
    assert settings_hash(s) == settings_hash(other) and len(settings_hash(s)) == 12
    other.objective.bead_nm = 80.0
    assert settings_hash(other) != settings_hash(s)


@pytest.mark.slow
def test_every_fit_appends_one_line_to_the_log(tmp_path):
    pytest.importorskip("torch")
    from smappy.plugins.scanned_beam import fit_one
    path = _simulated_tophat(tmp_path)
    s = _quick(path)
    s.save, s.report, s.log = False, False, str(tmp_path / "lab")
    fit_one(s)
    fit_one(s)
    lines = [json.loads(x) for x in (tmp_path / "lab" / "scanned_beam_log.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["settings"] == lines[1]["settings"] and lines[0]["result"] is None
    assert lines[0]["microscope"] == "PhaseFLUX" and "beam_vs_axis_um" in lines[0]["numbers"]


def test_the_photons_are_a_bleaching_curve_by_default_or_constant_or_free_per_slice():
    from smappy.plugins.scanned_beam import BLEACH_ORDER, scan_options
    pytest.importorskip("torch")
    s = ScannedBeamSettings()
    assert s.fit.photons == "bleaching"
    for choice, per_plane, order in (("bleaching", False, BLEACH_ORDER), ("constant", False, 0),
                                     ("per plane", True, None)):
        s.fit.photons = choice
        options = scan_options(s, "off", "gauss.tif")
        assert options.per_plane is per_plane
        if order is not None:
            assert options.bleach_order == order


def _row_with_aberrations() -> dict:
    return {"half_deviance": 100.0, "pixels": 100, "na": 1.2, "xyz": [0.0, 0.0, 0.0], "excitation_nm": 640.0,
            "mask": "half-moon", "iris_centre": [0.0, 0.0], "objective_na": 1.45,
            "mask_params": {"alpha": 1.0, "rotation": 0.0, "delta": np.pi / 4, "offset": 0.0},
            "lit": {"rms_waves": 0.05, "pv_waves": 0.2, "strehl": 0.9,
                    "modes_waves": {"astig 0": 0.04, "coma x": -0.02, "spherical": 0.01}}}


def test_the_aberrations_are_in_nm_by_default_and_phase_steps_in_pi():
    pytest.importorskip("torch")
    from smappy.plugins.scanned_beam import key_numbers
    said = dict(key_numbers(_row_with_aberrations()))
    assert said["aberrations over the lit pupil"].startswith("32 nm RMS")      # 0.05 waves of 640 nm
    assert "astig 0 +26 nm" not in said["aberrations over the lit pupil"]       # each mode, then the unit once
    assert "astig 0 +26" in said["aberrations over the lit pupil"]
    assert said["phase of the half without the step"] == "+0.250 π"
    waves = dict(key_numbers(_row_with_aberrations(), "waves"))
    assert waves["aberrations over the lit pupil"].startswith("0.050 waves RMS")
    rad = dict(key_numbers(_row_with_aberrations(), "rad"))
    assert rad["aberrations over the lit pupil"].startswith(f"{0.05 * 2 * np.pi:.3f} rad RMS")


def test_the_units_change_what_is_shown_never_what_is_logged_as_fitted():
    from smappy.plugins.scanned_beam import changed_settings, settings_hash
    s, t = ScannedBeamSettings(), ScannedBeamSettings(units="waves")
    assert settings_hash(s) == settings_hash(t) and changed_settings(t) == []


def _pdf_pages(path) -> int:
    """A PDF's page count, without a PDF library: matplotlib writes one page object per page."""
    import re
    return len(re.findall(rb"/Type\s*/Page\b", path.read_bytes()))


def _simulated_tophat(tmp_path):
    from uipsf.workflows.scan_beads import ScanOptions, simulate_scan
    options = ScanOptions(grid=32, apd_um=0.0, iris_z_mm=0.0, mask="top-hat")
    truth = {"iris.na": 1.2, "iris.centre": [0.03, -0.02], "mask.centre": [0.05, 0.0], "mask.radius": 0.7,
             "emitter.xyz": (0.0, 0.0, 100.0), "photons": 3e5, "background": 2.0}
    scan, _ = simulate_scan(options, truth, shape=(25, 25), step_nm=(50, 50))
    return write_scan(tmp_path / "tophat.tif", scan.stack, scan.z_nm)


def _quick(path) -> ScannedBeamSettings:
    s = ScannedBeamSettings(path=str(path))
    s.beam.iris, s.detector.diameter_um = "disc", 0.0
    s.fit.grid, s.fit.iterations = 32, 60
    # free per slice: in 60 iterations a bleaching curve's fit stops short of its optimum, and its Hessian then
    # gives the NA no error (at the default 300 the three photon models agree, 2026-12-18)
    s.fit.photons = "per plane"
    return s


@pytest.mark.slow
def test_a_scan_is_fitted_saved_and_drawn_again_from_its_file(tmp_path):
    pytest.importorskip("torch")
    from smappy.plugins.scanned_beam import fit_one, open_saved
    path = _simulated_tophat(tmp_path)
    done = fit_one(_quick(path))
    row = done.fit.row
    assert row["mask"] == "top-hat"
    assert row["na"] == pytest.approx(1.2, abs=0.01)
    assert row["mask_params"]["radius"] == pytest.approx(0.7, abs=0.01)
    assert row["mask_params"]["centre"] == pytest.approx([0.05, 0.0], abs=0.01)
    assert done.saved == tmp_path / "tophat_beam.json" and "top-hat radius" in done.text
    assert _pdf_pages(tmp_path / "tophat_beam.pdf") == 6           # the text and the five figures
    from smappy.config import config_dir
    lines = (config_dir() / "scanned_beam_log.jsonl").read_text().splitlines()
    logged = json.loads(lines[-1])
    assert logged["scan"] == str(path) and logged["result"] == str(done.saved)
    assert logged["numbers"]["na"] == pytest.approx(row["na"]) and logged["numbers"]["pattern_radius"] > 0
    again = open_saved(done.saved)
    assert np.allclose(again.fit.mu, done.fit.mu, rtol=1e-6)
    assert again.fit.row["na"] == row["na"]


@pytest.mark.slow
def test_a_scan_of_constant_brightness_is_fitted_with_one_photon_count_and_drawn_on_one_contrast(tmp_path):
    pytest.importorskip("torch")
    from matplotlib.figure import Figure

    from smappy.plugins.scanned_beam import SAME_CONTRAST, _plot, fit_one, open_saved
    path = _simulated_tophat(tmp_path)
    s = _quick(path)
    s.fit.photons, s.report = "constant", False
    done = fit_one(s)
    row = done.fit.row
    assert len(row["photons"]) == 1 and row["photons"][0] == pytest.approx(3e5, rel=0.02)
    assert row["na"] == pytest.approx(1.2, abs=0.01)
    assert np.allclose(open_saved(done.saved).fit.mu, done.fit.mu, rtol=1e-6)
    plot = _plot(done.fit, "planes")
    assert plot.switches == {SAME_CONTRAST: False}
    for same in (False, True):
        figure = Figure()
        plot.draw_into(figure, {SAME_CONTRAST: same})
        tops = {ax.images[0].get_clim()[1] for ax in figure.axes[:len(figure.axes) // 3]}
        assert (len(tops) == 1) == same
    figure = Figure()
    _plot(done.fit, "pupil", "nm").draw_into(figure)
    assert "nm" in figure.axes[2].get_title() and "π" in figure.axes[1].get_title()


@pytest.mark.slow
def test_a_report_of_saved_results_has_the_comparison_then_each_scans_pages(tmp_path):
    pytest.importorskip("torch")
    from smappy.plugins.scanned_beam import fit_one, open_saved, write_report
    path = _simulated_tophat(tmp_path)
    s = _quick(path)
    s.report, s.model_file = False, True
    done = fit_one(s)
    assert not (tmp_path / "tophat_beam.pdf").exists()
    from uipsf.export.scanned_model import load_scanned_model
    model = load_scanned_model(tmp_path / "tophat_beam.h5")
    assert np.allclose(model.fit().mu, done.fit.mu, rtol=1e-10)
    assert model.row["na"] == done.fit.row["na"] and float(model.std["iris.na"]) > 0
    again = open_saved(done.saved)
    assert again.fit.row["fitted"] == done.fit.row["fitted"]
    report = write_report([done, again], tmp_path / "both.pdf")
    assert _pdf_pages(report) == 1 + 2 * 6


@pytest.mark.slow
def test_the_window_fits_on_fit_and_holds_a_fits_beam_in_the_others(app, tmp_path):
    pytest.importorskip("torch")
    from smappy.calibrate.scanned_window import ScannedBeamWindow
    path = _simulated_tophat(tmp_path)
    window = ScannedBeamWindow(_quick(path))
    try:
        assert window.paths == [str(path)] and not window.results      # added, not fitted
        window.quiet_job = True
        window.fit()
        start = time.time()
        while window.busy and time.time() - start < 120:
            app.processEvents()
            time.sleep(0.02)
        assert not window.busy and window.last_error == ""
        assert window.table.rowCount() == 1 and window.table.item(0, 1).text() == "top-hat"
        assert "top-hat radius" in window.numbers.toPlainText()
        window.hold_beam()
        assert window.form.value().beam.beam_from == str(tmp_path / "tophat_beam.json")
        assert window.save_report(str(tmp_path / "report.pdf")) == tmp_path / "report.pdf"
        assert _pdf_pages(tmp_path / "report.pdf") == 6
        assert window.export_model(str(tmp_path / "exported.h5")) == tmp_path / "exported.h5"
    finally:
        if window._thread is not None:
            window._thread.quit()
            window._thread.wait()
        window.close()


@pytest.mark.slow
def test_a_scan_through_a_vortex_retarder_is_fitted_said_and_opened_again(tmp_path):
    """Linear x light, an m = 1 plate at 40°: 2δ − ψ = 80°, nearly azimuthal.  At exactly half a wave the plate
    turned by 90° is the same plate (M changes only its sign): its rotation is known modulo 90°."""
    pytest.importorskip("torch")
    from smappy.plugins.scanned_beam import fit_one, open_saved
    from uipsf.workflows.scan_beads import ScanOptions, simulate_scan
    options = ScanOptions(grid=32, apd_um=0.0, iris_z_mm=0.0, retarder=1)
    truth = {"iris.na": 1.2, "iris.centre": [0.03, -0.02], "retarder.rotation": np.radians(40.0),
             "retarder.centre": [0.04, 0.0], "emitter.xyz": (0.0, 0.0, 100.0), "photons": 3e5, "background": 2.0}
    scan, _ = simulate_scan(options, truth, shape=(25, 25), step_nm=(50, 50))
    path = write_scan(tmp_path / "plate.tif", scan.stack, scan.z_nm, label="bypass", active="0")
    s = _quick(path)
    s.pattern, s.beam.polarisation, s.fit.iterations = "none", "linear", 200
    s.retarder.plate = "m = 1"
    done = fit_one(s)
    r = done.fit.row["retarder"]
    assert r["rotation_deg"] % 90.0 == pytest.approx(40.0, abs=2.0)
    assert done.fit.row["azimuthal_share"] == pytest.approx(np.sin(np.radians(80.0)) ** 2, abs=0.02)
    assert r["centre"] == pytest.approx([0.04, 0.0], abs=0.005)
    assert "vortex retarder (m = 1)" in done.text and "light polarised azimuthally" in done.text
    assert not any("azimuthal" in w for w in done.warnings)
    again = open_saved(done.saved)
    assert np.allclose(again.fit.mu, done.fit.mu, rtol=1e-6)


def _imspector(lit: bool) -> str:
    """Imspector's parameter tree as an .msr stack carries it, cut to what `msr_optics` reads: the channel's
    laser and detector, the pinhole, the objective, the SLM."""
    laser = ("<item><active>1</active><id>MINFLUX640</id><power><calibrated>2</calibrated></power></item>"
             if lit else "")
    channel = ("Ch1", "DET4", 650e-9, 685e-9) if lit else ("Ch2", "PMT1", 500e-9, 550e-9)
    slm = ("<SLM640><prop_driver>Hamamatsu SLM Driver</prop_driver><slm><serial>LSH0804199</serial></slm>"
           "<split_area>1</split_area><pattern_parameters>"
           "<beam_diameter>0.003</beam_diameter><radius>0.65 0.54</radius><phase_delay_vortex>-2 2</phase_delay_vortex>"
           "<offset><item><x>-1</x><y>-46</y></item><item><x>73</x><y>-79</y></item></offset>"
           "<aberrations><spherical>0</spherical><coma><x>0.05</x><y>-0.15</y></coma></aberrations>"
           "</pattern_parameters></SLM640>")
    return (f"<root><hwr><Pinhole><system_magnification>1.5</system_magnification></Pinhole>{slm}</hwr><doc>"
            f"<ExpControl><measurement><channels><item><name>{channel[0]}</name><detsel>"
            f"<detector>{channel[1]}</detector><spectral_range><min>{channel[2]}</min><max>{channel[3]}</max>"
            f"</spectral_range></detsel><lasers>{laser}"
            "<item><active>0</active><id>MINFLUX488</id></item></lasers></item></channels></measurement></ExpControl>"
            "<Pinhole><size_used>6e-05</size_used><size_used_au>0.83</size_used_au></Pinhole>"
            "<IX83><light_path><oblens>100X_NA1.4_oil_UPLXAPO100XO</oblens></light_path></IX83>"
            "<SLM640><is_active>1</is_active><pattern_generator_modes>0 1</pattern_generator_modes></SLM640>"
            "</doc><meta_data><dwelltime_per_pixel>1e-05</dwelltime_per_pixel></meta_data></root>")


def write_msr(path, field, step_nm=20.0, number=7, second=None, z_step_nm=None):
    """``field`` (planes, y, x) as an Abberior .msr holds a z stack: channel Ch1, lit by the 640 nm laser, its
    planes ``z_step_nm`` apart (the lateral step when None) and centred on z 0, beside a 2-D overview and
    ``second`` (or a flat field) in Ch2, which no laser lit."""
    from smappy.io.msr_write import image_stack, write_obf
    K, Y, X = field.shape
    s, dz = step_nm * 1e-9, (z_step_nm or step_nm) * 1e-9

    def z_stack(name, data, lit):
        return (name, (X, Y, K, 1), (X * s, Y * s, K * dz, 1.0), (0.0, 0.0, -K * dz / 2, 0.0), 0x08,
                np.asarray(data, "<i2").tobytes(), {"imspector": _imspector(lit)})
    overview = image_stack(f"Ch1 {{{number - 1}}}", field.sum(0) / K, s)
    second = np.full(field.shape, 150.0) if second is None else second
    write_obf(path, [overview, z_stack(f"Ch1 {{{number}}}", field, True),
                     z_stack(f"Ch2 {{{number}}}", second, False)])
    return path


def _two_beads(K=5, Y=60, X=80, step_nm=20.0):
    """A field of two Gaussian beads 0.8 µm apart in x, the right one the brighter, on a background of 2."""
    z = (np.arange(K) - (K - 1) / 2)[:, None, None]
    yy, xx = np.mgrid[:Y, :X]
    field = np.full((K, Y, X), 2.0)
    for x0, height in ((25, 120.0), (65, 200.0)):
        width = 6.0 * np.sqrt(1 + (z / 2.0) ** 2)
        field = field + height / width ** 2 * 36 * np.exp(-((xx - x0) ** 2 + (yy - 30) ** 2) / (2 * width ** 2))
    return np.round(field)


def test_an_msr_offers_its_lit_z_stacks_with_their_step_planes_and_optics(tmp_path):
    from smappy.calibrate.scanned import msr_stacks
    path = write_msr(tmp_path / "beads.msr", _two_beads())
    stacks = msr_stacks(path)
    assert [s.name for s in stacks] == ["Ch1 {7}"]              # the overview is no z stack, Ch2 no laser lit
    assert [s.name for s in msr_stacks(path, lit_only=False)] == ["Ch1 {7}", "Ch2 {7}"]
    s = stacks[0]
    assert s.shape == (5, 60, 80) and s.step_nm == pytest.approx((20.0, 20.0))
    assert s.z_nm == pytest.approx([-40, -20, 0, 20, 40])        # each plane's centre, the axis's offset its edge
    o = s.optics
    assert o["excitation_nm"] == 640.0 and o["emission_nm"] == pytest.approx(667.5)
    assert o["na"] == 1.4 and o["pinhole_um"] == pytest.approx(60.0) and o["magnification"] == 150.0
    assert s.slm == "SLM640 modes 0 1"
    seen = describe_scan(path, stack="7")
    assert seen["stack"] == "Ch1 {7}" and seen["stacks"] == ["Ch1 {7}"] and seen["pattern"] == "none"
    with pytest.raises(ValueError, match="no z stack"):
        describe_scan(path, stack="8")


def test_the_beads_of_a_field_are_found_brightest_first_and_one_is_cut_out_clear_of_its_neighbour(tmp_path):
    from smappy.calibrate.scanned import find_beads
    field = _two_beads()
    beads = find_beads(field, (20.0, 20.0), box_um=1.0)
    assert [(b.x, b.y) for b in beads] == [(65, 30), (25, 30)]
    assert all(b.crowded for b in beads)                        # 0.8 µm apart: boxes of ±0.5 µm, not ±1
    assert beads[0].half_px == 25
    path = write_msr(tmp_path / "beads.msr", field)
    scan = read_scan(path, stack="Ch1 {7}", bead=2)
    assert scan.bead == 2 and scan.beads == 2 and scan.box == (0, 5, 51, 51)
    assert scan.stack.shape == (5, 51, 51) and scan.tag == "Ch1-7_b2" and scan.name == "beads Ch1 {7} bead 2"
    assert any("neighbour" in note for note in scan.notes)
    auto = read_scan(path)                                      # the first lit stack, its brightest bead
    assert auto.bead == 1 and auto.box[0] == 40
    with pytest.raises(ValueError, match="holds 2"):
        read_scan(path, bead=3)
    one = write_scan(tmp_path / "one.tif", _two_beads(X=50)[:, :, :50], np.arange(5) * 20.0)
    assert read_scan(one, (1324.0, 1907.0)).box is None         # a field of one bead stays whole


def test_an_msrs_optics_are_the_fits_on_auto_and_its_scans_are_saved_by_stack_and_bead(tmp_path):
    from smappy.calibrate.scanned import msr_stacks
    from smappy.plugins.scanned_beam import (entries_of, entry_label, optics, result_path, scan_entry, scan_options,
                                             split_entry)
    path = write_msr(tmp_path / "beads.msr", _two_beads())
    said = msr_stacks(path)[0].optics
    assert msr_stacks(path)[0].slm_settings == {"SLM640": {
        "modes": [0.0, 1.0], "driver": "Hamamatsu SLM Driver", "split": True, "beam_diameter_mm": 3.0,
        "radius": [0.65, 0.54], "vortex_charge": [-2.0, 2.0], "offset": [[-1.0, -46.0], [73.0, -79.0]],
        "corrections": {"spherical": 0.0, "coma x": 0.05, "coma y": -0.15}}}
    s = ScannedBeamSettings(path=str(path))
    s.detector.magnification = 100.0
    values, origin = optics(s, said)
    assert {k: values[k] for k in ("na", "excitation_nm", "emission_nm", "apd_um", "pinhole_mag", "iris")} == \
        {"na": 1.4, "excitation_nm": 640.0, "emission_nm": 667.5, "apd_um": 60.0, "pinhole_mag": 100.0,
         "iris": "disc"}
    assert origin["na"] == "the file" and origin["pinhole_mag"] == "typed" and origin["iris"] == "Abberior MINFLUX Vienna"
    options = scan_options(s, said=said)
    assert (options.na, options.apd_um, options.pinhole_mag) == (1.4, 60.0, 100.0)
    assert options.iris_z_mm == 0.0                              # the SLM's own area: a disc, no shadow
    state = ScannedBeamCalibration().describe(None, s)
    assert state.hints["microscope"] == "Abberior MINFLUX Vienna" and state.notice.text.startswith("Abberior MINFLUX Vienna")
    assert state.hints["objective.na"] == "1.4 (the file)" and "detector.magnification" not in state.hints
    assert state.hints["beam.iris"] == "iris, disc" and not state.active["beam.iris_mm"]
    assert state.shown["stack"] and ("Ch1 {7}", "Ch1 {7}") in state.choices["stack"]
    assert "Ch1 {7}" in state.notice.text
    entries = entries_of(path)
    assert [split_entry(e) for e in entries] == [(str(path), "Ch1 {7}", 1), (str(path), "Ch1 {7}", 2)]
    assert entry_label(entries[1]) == "beads.msr  Ch1 {7}  bead 2"
    assert scan_entry(path) == str(path) and split_entry(str(path)) == (str(path), "", 0)
    assert result_path(path, "Ch1-7_b2") == tmp_path / "beads_Ch1-7_b2_beam.json"


def test_the_microscope_is_the_one_the_file_names_and_a_tiff_of_another_is_not_a_phasefluxs(tmp_path):
    from smappy.calibrate.scanned import read_scan, scan_microscope
    from smappy.plugins.scanned_beam import microscope_of, optics, scan_options
    stack, z = np.full((3, 8, 8), 5.0), np.array([-100.0, 0.0, 100.0])
    ours = write_scan(tmp_path / "phaseflux.tif", stack, z)
    other = write_scan(tmp_path / "other.tif", stack, z, slm="")
    assert scan_microscope(ours).name == "PhaseFLUX" and scan_microscope(other).microscope is None
    s = ScannedBeamSettings(path=str(ours))
    values, origin = optics(s)
    assert (values["iris"], values["iris_mm"], values["apd_um"], values["pinhole_mag"], values["slm_to_bfp"]) == \
        ("shadow", 65.0, 90.0, 25.0, 4.0)
    assert values["nm_per_v"] == (1324.0, 1907.0) and set(origin.values()) == {"PhaseFLUX"}
    assert read_scan(ours).step_nm == pytest.approx((STEP_V[0] * 1324.0, STEP_V[1] * 1907.0), rel=1e-4)
    assert scan_options(s, "1Dz29px").iris_z_mm == 65.0         # its iris's shadow, 65 mm before the SLM
    # another microscope's TIFF: no shadow, an open detector, and its volts not read as the PhaseFLUX's
    s = ScannedBeamSettings(path=str(other))
    values, origin = optics(s)
    assert (values["iris"], values["apd_um"], values["nm_per_v"]) == ("disc", 0.0, None)
    assert scan_options(s, "1Dz29px").iris_z_mm == 0.0
    with pytest.raises(ValueError, match="scanner is not known"):
        read_scan(other)
    state = ScannedBeamCalibration().describe(None, s)
    assert state.hints["microscope"] == "not recognised" and state.notice.window == "microscope manager"
    s.scan.nm_per_v_x = 1000.0                                   # one typed, the other the microscope's
    s.microscope = "PhaseFLUX"
    assert microscope_of(s)[0] == "PhaseFLUX" and optics(s)[0]["nm_per_v"] == (1000.0, 1907.0)
    assert optics(s)[0]["iris"] == "shadow"
    s.beam.iris = "disc"                                         # typed wins over the microscope's
    assert optics(s)[1]["iris"] == "typed" and scan_options(s).iris_z_mm == 0.0


@pytest.mark.slow
def test_a_bead_cut_from_an_msr_field_is_fitted_saved_by_its_stack_and_bead_and_opened_again(tmp_path):
    pytest.importorskip("torch")
    from uipsf.workflows.scan_beads import ScanOptions, simulate_scan

    from smappy.plugins.scanned_beam import fit_one, open_saved
    # a top-hat, as the other fits here: a Gaussian beam's NA trades off against its fill's width; two beads
    # 2 µm apart, the left the brighter
    options = ScanOptions(grid=32, apd_um=0.0, iris_z_mm=0.0, mask="top-hat", na=1.4, excitation_nm=640.0,
                          emission_nm=667.5)
    truth = {"iris.na": 1.2, "iris.centre": [0.03, -0.02], "mask.centre": [0.05, 0.0], "mask.radius": 0.7,
             "emitter.xyz": (0.0, 0.0, 100.0), "photons": 3e5, "background": 2.0}
    # the field simulated whole, each bead with all its light: a bead simulated alone and pasted into a larger
    # field has its out-of-focus tails cut at its square, which reads as a higher NA
    left, _ = simulate_scan(options, dict(truth, **{"emitter.xyz": (-900.0, 0.0, 100.0)}), shape=(41, 81),
                            step_nm=(50, 50))
    right, _ = simulate_scan(options, dict(truth, **{"emitter.xyz": (1100.0, 0.0, 100.0), "photons": 1.2e5,
                                                     "background": 1e-6}), shape=(41, 81), step_nm=(50, 50))
    dz = float(np.diff(left.z_nm)[0])
    path = write_msr(tmp_path / "field.msr", left.stack + right.stack, step_nm=50.0, z_step_nm=dz)
    s = _quick(path)
    s.stack, s.pattern = "7", "top-hat"                        # an .msr does not say its SLM's pattern
    done = fit_one(s)
    row = done.fit.row
    assert row["stack"] == "Ch1 {7}" and row["bead"] == 1 and row["beads_in_field"] == 2
    assert row["optics_from"]["na"] == "the file" and row["optics"]["excitation_nm"] == 640.0
    assert row["iris"] == "disc" and row["slm_settings"]["SLM640"]["corrections"]["coma y"] == -0.15
    # the bead cut out alone gives 1.197; the neighbour's out-of-focus light in the ±1 µm box takes 0.013 off
    assert row["na"] == pytest.approx(1.2, abs=0.02)
    assert row["mask_params"]["radius"] == pytest.approx(0.7, abs=0.01)
    assert done.saved == tmp_path / "field_Ch1-7_b1_beam.json"
    assert (tmp_path / "field_Ch1-7_b1_beam.pdf").exists() and done.entry == f"{path}::Ch1 {{7}}::1"
    again = open_saved(done.saved)
    assert np.allclose(again.fit.mu, done.fit.mu, rtol=1e-6) and again.tag == "Ch1-7_b1"


def test_the_window_lists_an_msrs_beads_as_scans_and_rings_them_in_their_field(app, tmp_path):
    from smappy.calibrate.scanned_window import ScannedBeamWindow
    path = write_msr(tmp_path / "beads.msr", _two_beads())
    window = ScannedBeamWindow()
    try:
        window.add_paths([path])
        assert [window.file_list.item(i).text() for i in range(window.file_list.count())] == \
            ["beads.msr  Ch1 {7}  bead 1", "beads.msr  Ch1 {7}  bead 2"]
        s = window.settings(window.paths[1])
        assert (s.path, s.stack, s.bead) == (str(path), "Ch1 {7}", 2)
        browser = window.stack_browser
        assert browser.acquisitions == window.paths and browser.stacks(1)[0].images.shape == (5, 60, 80)
        assert sorted((x, y) for a, x, y, _ in browser.positions if a == 1) == [(25, 30), (65, 30)]
        assert browser.states == {"0:1": "used", "0:2": "found", "1:1": "found", "1:2": "used"}
        window.add_paths([path])                                # added again: nothing doubled
        assert len(window.paths) == 2
    finally:
        window.close()
        window.deleteLater()
