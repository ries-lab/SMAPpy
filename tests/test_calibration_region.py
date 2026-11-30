"""The PSF calibration's region: drawn on the Stacks page, one input every method's spot finding
asks, and beads found before it was drawn marked by it at once."""
import numpy as np
import pytest

from smappy.calibrate.core import CalibrationSettings, find_peaks
from smappy.drawn_region import RegionSettings, make


def rect(kind, x0, y0, x1, y1, shape="rectangle"):
    return make(kind, shape, [[x0, y0], [x1, y1]])


def beads_stack(positions=((10, 10), (40, 12), (25, 35)), shape=(48, 56)):
    """Eleven planes of Gaussian beads at (x, y), brightest in the middle plane."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    planes = []
    for z in range(-5, 6):
        plane = np.full(shape, 100.0)
        for x, y in positions:
            width = 1.5 + 0.1 * abs(z)
            plane += 2000 / width ** 2 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * width ** 2))
        planes.append(plane)
    return np.random.default_rng(1).poisson(np.array(planes)).astype(np.float32)


def found_xy(images, region):
    yx = find_peaks(images, CalibrationSettings(region=region))[0]
    return sorted((int(x), int(y)) for y, x in yx)


def test_a_drawn_region_keeps_the_beads_inside_and_cuts_out_the_left_out():
    images = beads_stack()
    assert found_xy(images, None) == [(10, 10), (25, 35), (40, 12)]
    assert found_xy(images, [rect("include", 0, 0, 30, 47)]) == [(10, 10), (25, 35)]
    assert found_xy(images, [rect("include", 0, 0, 30, 47), rect("exclude", 5, 5, 15, 15, "ellipse")]) == \
        [(25, 35)]
    # a script's (x, y, width, height) box is a rectangle to fit in, as before
    assert found_xy(images, (35, 5, 10, 10)) == [(40, 12)]


def test_the_one_region_is_handed_to_every_methods_spot_finder_in_its_own_field():
    from smappy.calibrate.fourpi_beads import FourPiBeadSettings
    from smappy.calibrate.insitu import InSituSettings
    from smappy.calibrate.molecule_stack import MoleculeStackSettings
    from smappy.calibrate.psf_run import with_region
    shapes = [rect("include", 0, 0, 30, 30)]
    inputs = with_region({"detection": CalibrationSettings(), "molecules": MoleculeStackSettings(),
                          "fourpi": FourPiBeadSettings()}, RegionSettings(shapes=shapes))
    assert inputs["detection"].region == shapes
    assert inputs["molecules"].drawn_region == shapes and callable(inputs["molecules"].region)
    assert inputs["fourpi"].region == shapes
    insitu = with_region({"detection": InSituSettings()}, RegionSettings(shapes=shapes))
    assert insitu["detection"].region == shapes
    # off, or nothing drawn: a script's own region stays
    kept = with_region({"detection": CalibrationSettings(region=(0, 0, 5, 5))},
                       RegionSettings(shapes=shapes, use=False))
    assert kept["detection"].region == (0, 0, 5, 5)


def test_the_plugin_reads_the_region_part():
    from smappy.calibrate.psf_run import _region_part
    from smappy.plugins.psf_calibration import PSFCalibration, part_of
    settings = PSFCalibration.Settings(region=RegionSettings(shapes=[rect("exclude", 0, 0, 4, 4)]))
    assert _region_part(part_of(settings, dual=False)).shapes[0]["kind"] == "exclude"


def test_two_colour_beads_are_judged_by_the_region_and_its_copy_on_the_other_half():
    from smappy.channels import ChannelLayout as Layout
    from smappy.drawn_region import channel_region, keep, shifted
    halves = Layout([(0, 0, 30, 48), (30, 0, 30, 48)], flips=[(False, False), (True, False)])
    judged = channel_region([rect("include", 0, 0, 14, 47)], halves)     # the left part of channel 0
    # channel 1 is mirrored: the copy is its right part, at x 45..59 of the frame, 15..29 of its crop
    crop = shifted(judged, -30, 0)
    assert keep(np.array([20.0, 5.0]), np.array([10.0, 10.0]), crop).tolist() == [True, False]


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_a_region_drawn_after_detection_marks_the_beads_outside_and_lets_them_in_again(app):
    from types import SimpleNamespace

    from smappy.calibrate.psf_methods import Detected
    from smappy.calibrate.psf_window import PSFCalibrationWindow
    window = PSFCalibrationWindow()
    window.method_box.setCurrentText("bead average")
    positions = [(0, 10.0, 10.0, 0), (0, 40.0, 12.0, 1), (0, 25.0, 35.0, 2)]
    window._show_detected(Detected(found=SimpleNamespace(records=[{"x_px": x, "y_px": y} for _, x, y, _ in positions],
                                                         sources=[]), text="3 beads", positions=positions))
    window.marks[2] = "exclude"                                   # by hand: stays the user's
    window._region_drawn([rect("include", 0, 0, 30, 47)])
    assert window.region_form.value().shapes[0]["shape"] == "rectangle"
    assert window.marks == {1: "exclude", 2: "exclude"}
    window._region_drawn([])                                      # cleared: bead 1 let in, bead 2 kept out
    assert window.marks == {2: "exclude"}
    assert window.stack_browser.region is window.region_edit
    window.close()


def test_the_region_editor_draws_on_the_stacks_page(app, tmp_path):
    import tifffile

    from smappy.calibrate.psf_window import PSFCalibrationWindow
    path = tmp_path / "beads.tif"
    tifffile.imwrite(path, beads_stack().astype(np.uint16))
    window = PSFCalibrationWindow()
    window.method_box.setCurrentText("bead average")
    window.stack_browser.set_paths([str(path)])
    editor = window.stack_browser.region_editor
    assert editor.ax is window.stack_browser.figure.axes[0] and not editor.isHidden()
    editor.arm("include")
    from test_fit_region import drag
    drag(editor, (0, 0), (30, 47))
    assert len(window.region_form.value().shapes) == 1 and window.region_edit.shapes == window.region_form.value().shapes
    window.close()


def test_best_grid_puts_the_panels_where_they_are_largest():
    from matplotlib.figure import Figure

    from smappy.figure_layout import arrange, best_grid, grids
    assert grids(3) == [(1, 3), (2, 2), (3, 1)] and grids(2) == [(1, 2), (2, 1)]
    assert best_grid(3, Figure(figsize=(15, 5)), (64, 64)) == (1, 3)
    assert best_grid(3, Figure(figsize=(5, 15)), (64, 64)) == (3, 1)
    assert best_grid(3, Figure(figsize=(9, 9)), (64, 64)) == (2, 2)
    assert best_grid(3, Figure(figsize=(9, 9)), (64, 256)) == (3, 1)        # a wide frame: below each other
    figure = Figure(figsize=(9, 9))
    axes = arrange(figure, 3, (64, 64))
    assert len(figure.axes) == 3 and len(axes) == 3                         # the empty place has no axis


def test_a_region_drawn_on_one_half_of_a_split_chip_keeps_the_same_beads_in_both():
    from dataclasses import replace

    from smappy.calibrate.dual import collect_dual_beads
    from test_dual_calibration import synthetic
    stack, settings = synthetic("up-down", "upper")                # nine beads a half, 66 px apart
    middle = [rect("exclude", 95, 95, 121, 121, "ellipse")]         # the middle bead of the upper half
    beads = collect_dual_beads([stack], replace(settings, region=middle))
    assert [len(c.records) for c in beads.channels] == [8, 8]      # and its copy on the lower half
    for channel in beads.channels:
        assert all(abs(r["x_px"] - 108) > 5 or abs(r["y_px"] % 220 - 108) > 5 for r in channel.records)
