"""Layers in the Render tab: what a new one inherits, and what the strip shows.

A second layer is nearly always the first one with one thing changed, so
`add_layer` copies rather than starting from the defaults; and the strip has
two things to say at once -- which layer is drawn, and which one the controls
below edit -- which is why they use different cues.
"""
import dataclasses

import numpy as np
import pytest

pytest.importorskip("PySide6")

from smappy import lut as luts                                         # noqa: E402
from smappy.io.formats import FileInfo                                # noqa: E402
from smappy.locs import Localizations                                 # noqa: E402
from smappy.session import Session                                    # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def table(seed, n=4000):
    rng = np.random.default_rng(seed)
    return Localizations({
        "x_nm": rng.uniform(0, 10_000, n).astype(np.float32),
        "y_nm": rng.uniform(0, 10_000, n).astype(np.float32),
        "frame": rng.integers(0, 200, n).astype(np.int64),
        "photons": rng.uniform(100, 900, n).astype(np.float32),
        "xy_err_nm": rng.uniform(5, 25, n).astype(np.float32),
    }, {"units": "nm"})


def two_files():
    session = Session()
    session.add_file(table(0), FileInfo("a.hdf5", "/a.hdf5", "smappy"))
    session.add_file(table(1), FileInfo("b.hdf5", "/b.hdf5", "smappy"))
    return session


def test_a_new_layer_is_a_copy_of_the_one_it_was_added_from():
    session = two_files()
    first = session.layers[0]
    first.set_files([1])
    first.set_bound("photons", 200.0, 800.0)
    first.set_display(dataclasses.replace(first.get_display(), lut="viridis",
                                          invert=True, gamma=0.7))
    first.state.settings = dataclasses.replace(first.state.settings, mode="gauss",
                                               sigma=12.0)

    second = session.add_layer(like=0)

    assert second.files == [1]                      # including the file it shows
    assert second.ranges["photons"] == (200.0, 800.0)
    assert (second.get_display().lut, second.get_display().invert) == ("viridis", True)
    assert second.get_display().gamma == pytest.approx(0.7)
    assert (second.state.settings.mode, second.state.settings.sigma) == ("gauss", 12.0)
    assert second.grouped == first.grouped
    # copies, not the same objects: editing one layer must not move the other
    assert second.get_display() is not first.get_display()
    assert second.state.settings is not first.state.settings


def test_without_a_template_a_new_layer_still_starts_empty_and_default():
    session = two_files()
    session.layers[0].set_bound("photons", 200.0, 800.0)
    fresh = session.add_layer()
    assert fresh.files == []                        # pick the file(s) it shows
    assert fresh.ranges.get("photons") != (200.0, 800.0)


def test_the_add_button_copies_the_layer_the_tab_is_on_and_moves_to_it(app):
    from smappy.gui.render_tab import RenderTab
    session = two_files()
    tab = RenderTab(session)
    session.layers[0].set_bound("photons", 300.0, 700.0)

    tab.strip._add()

    assert tab.strip.current == 1 and tab.filter.layer_index == 1
    assert session.layers[1].ranges["photons"] == (300.0, 700.0)


def test_the_strip_says_visible_and_selected_in_different_ways(app):
    from smappy.gui.render_tab import RenderTab
    session = two_files()
    tab = RenderTab(session)
    tab.strip._add()                                # two layers, on the second
    chosen, other = tab.strip.buttons[1], tab.strip.buttons[0]
    assert "palette(highlight)" in chosen.styleSheet()
    assert "palette(highlight)" not in other.styleSheet()
    assert "bold" in chosen.styleSheet() and "line-through" not in chosen.styleSheet()

    tab.strip._toggle_visible(1)                    # hide the selected layer

    assert "line-through" in chosen.styleSheet()    # not drawn any more
    assert "palette(highlight)" in chosen.styleSheet()   # but still the one edited
    assert tab.strip.current == 1


def test_invert_reaches_the_layer_and_the_form_reads_it_back(app):
    from smappy.gui.render_tab import RenderTab
    session = two_files()
    tab = RenderTab(session)
    tab.invert.setChecked(True)
    assert session.layers[0].get_display().invert
    tab.strip._add()                                # the copy has it too
    assert tab.invert.isChecked() and session.layers[1].get_display().invert
    tab._bind_layer(0)
    assert tab.invert.isChecked()


def test_white_background_turns_the_picture_over_once(app):
    """White paper is a property of the picture: every layer takes the setting,
    and the sum is turned over once -- a white ground added to a white ground
    would swallow everything drawn on either of them."""
    from smappy.gui.render_tab import RenderTab
    from smappy.gui.render_view import RenderView

    session = two_files()
    view = RenderView(session)
    tab = RenderTab(session, view)
    session.add_layer(like=0)
    # ramps of one colour, which white paper only turns over; a ramp of several
    # colours is also drawn backwards there (`lut.intensity_table`)
    for layer, name in zip(session.layers, ("red", "cyan")):
        layer.set_display(dataclasses.replace(layer.get_display(), lut=name))
    fov = view.current_fov(200, 160)

    dark = view.panel_images(fov, ["overlay"])[0]
    assert dark[0, 0].max() < 0.05                      # the ground is black

    tab.white.setChecked(True)
    assert all(l.get_display().white_background for l in session.layers)
    light = view.panel_images(fov, ["overlay"])[0]
    assert light[0, 0].min() > 0.95                     # ...and now white
    assert (light.min(axis=2) < 0.6).sum() > 100        # with the ink still on it
    # the same picture, turned over: brightness flipped, hue kept
    assert np.allclose(light, luts.on_white(dark), atol=1e-6)

    tab.white.setChecked(False)
    assert not any(l.get_display().white_background for l in session.layers)


def test_the_editable_fields_are_marked_and_the_read_only_ones_are_not():
    """"Which of these can I change?" should be answerable at a glance: an
    editable field gets the base colour and a border, a read-only one keeps
    the window's."""
    from PySide6.QtWidgets import QApplication

    from smappy.gui.widgets import EDITABLE_STYLE, apply_style

    app = QApplication.instance() or QApplication([])
    before = app.styleSheet() or ""
    try:
        apply_style(app)
        assert EDITABLE_STYLE in app.styleSheet()
        apply_style(app)                     # twice does not stack it
        assert app.styleSheet().count(EDITABLE_STYLE) == 1
        assert 'QPlainTextEdit[readOnly="true"]' in EDITABLE_STYLE
        assert "palette(base)" in EDITABLE_STYLE       # not a hard-coded white
    finally:
        app.setStyleSheet(before)


def test_copying_settings_from_another_layer_takes_only_what_is_asked_for():
    """What makes two layers two -- the filter, which file each shows -- must
    not ride along with "make this one look like that one"."""
    import dataclasses

    from smappy.session import Session

    session = Session(_layer_table())
    session.add_layer(like=0)
    first, second = session.layers
    first.set_display(dataclasses.replace(first.get_display(), lut="red hot"))
    first.state.settings = dataclasses.replace(first.state.settings, sigma=7.0)
    second.set_bound("photons", 700, None)

    session.copy_layer(0, 1)
    assert second.get_display().lut == "red hot"
    assert second.state.settings.sigma == 7.0
    assert second.ranges["photons"] == (700, None)

    # and the bounds when they are asked for: the other layer's, not both
    session.copy_layer(0, 1, display=False, bounds=True)
    assert "photons" not in second.ranges
    assert second.ranges == first.ranges


def test_copying_a_layer_onto_itself_or_out_of_range_does_nothing():
    from smappy.session import Session

    session = Session(_layer_table())
    session.add_layer(like=0)
    before = dict(session.layers[1].ranges)
    session.copy_layer(1, 1, bounds=True)
    session.copy_layer(5, 1, bounds=True)
    assert dict(session.layers[1].ranges) == before


def _layer_table(n=2000):
    import numpy as np

    from smappy.locs import Localizations

    rng = np.random.default_rng(0)
    return Localizations({"x_nm": rng.uniform(0, 1000, n),
                          "y_nm": rng.uniform(0, 1000, n),
                          "frame": (np.arange(n) % 50).astype(np.int64),
                          "photons": rng.exponential(500, n),
                          "xy_err_nm": rng.uniform(5, 40, n)}, {})


def test_the_invert_tick_is_the_layers_invert():
    """One tick, as SMAP: what it does follows what the colour codes
    (`lut.field_inversion`), so there is no second choice beside it."""
    import dataclasses

    from PySide6.QtWidgets import QApplication

    from smappy.gui.render_tab import RenderTab
    from smappy.session import Session

    QApplication.instance() or QApplication([])
    session = Session()
    tab = RenderTab(session)
    session.set_locs(_layer_table())
    layer = session.layers[0]

    assert layer.get_display().invert is False
    tab.invert.setChecked(True)
    assert layer.get_display().invert is True
    tab.invert.setChecked(False)
    assert layer.get_display().invert is False
    layer.set_display(dataclasses.replace(layer.get_display(), invert=True))
    tab._bind_layer(0)
    assert tab.invert.isChecked()


def test_render_modes_read_in_words_and_store_the_short_key(app):
    from smappy.gui.render_tab import RenderTab
    session = two_files()
    tab = RenderTab(session)
    shown = [tab.mode.itemText(i) for i in range(tab.mode.count())]
    assert shown == ["Gaussian (precision)", "Gaussian (fixed)", "histogram",
                     "diffraction-limited", "tracks", "Voronoi density"]
    tab.mode.setCurrentText("histogram")             # as a click on the list
    assert session.layers[0].state.settings.mode == "hist"
    tab.set_mode("gauss")
    assert session.layers[0].state.settings.mode == "gauss"
    # a layer whose settings say "dl" -- a saved workspace, a chain -- shows it
    session.layers[0].state.settings = dataclasses.replace(
        session.layers[0].state.settings, mode="dl")
    tab._bind_layer(0)
    assert tab.mode.currentText() == "diffraction-limited"


def test_the_quick_filter_buttons_are_words_and_all_eight_fit_the_column(app):
    from smappy.gui.render_tab import RenderTab
    from smappy.gui.widgets import CONTROL_WIDTH
    def full(seed):
        """Every column with a quick button."""
        base, rng = table(seed), np.random.default_rng(seed)
        columns = {name: np.asarray(base[name]) for name in base}
        for name in ("z_nm", "logl_rel", "sigma_nm"):
            columns[name] = rng.uniform(1, 100, len(base)).astype(np.float32)
        columns["channel"] = rng.integers(0, 2, len(base))
        return Localizations(columns, {"units": "nm"})

    session = Session()
    session.add_file(full(0), FileInfo("a.hdf5", "/a.hdf5", "smappy"))
    session.add_file(full(1), FileInfo("b.hdf5", "/b.hdf5", "smappy"))
    tab = RenderTab(session)
    buttons = {name: b.text() for name, b in tab.filter.quick.items()}
    assert buttons == {"xy_err_nm": "precision", "logl_rel": "fit quality",
                       "frame": "frame", "z_nm": "z", "photons": "photons",
                       "sigma_nm": "PSF", "channel": "channel", "filenumber": "file"}
    assert tab.filter.quick["logl_rel"].toolTip().startswith("logl_rel;")
    assert tab.filter.minimumSizeHint().width() <= CONTROL_WIDTH


def test_the_contrast_switches_to_an_absolute_maximum_where_the_view_was(app):
    from smappy.gui.render_tab import RenderTab
    from smappy.picture import FrameSource, ViewFrame
    from smappy.render import FieldOfView, normalize
    session = two_files()
    source = FrameSource()
    source.frame = ViewFrame((0.0, 10_000.0), (0.0, 10_000.0), 20.0)
    session.view_frames["2D"] = source
    tab = RenderTab(session)
    assert not tab.maximum.isVisibleTo(tab) and tab.contrast.isVisibleTo(tab)
    tab.scale.setCurrentIndex(tab.scale.findData(True))
    display = session.layers[0].get_display()
    assert display.absolute and tab.maximum.isVisibleTo(tab)
    # full scale where the quantile had it, to the three figures it is
    # rounded to (`round_significant`): the picture does not jump
    _, rendered = session.layers[0].render(
        FieldOfView.from_range((0.0, 10_000.0), (0.0, 10_000.0), 20.0))
    quantile = dataclasses.replace(display, absolute=False)
    assert display.pixel_max(rendered) == pytest.approx(
        normalize(rendered.weight, None, quantile.contrast)[1], rel=5e-3)
    tab.scale.setCurrentIndex(tab.scale.findData(False))
    assert not session.layers[0].get_display().absolute
    assert session.layers[0].get_display().maximum == pytest.approx(display.maximum)


def test_a_new_file_keeps_the_filters_the_last_ones_layer_had():
    session = Session(table(0))
    session.layers[0].set_bound("photons", 300.0, None)
    session.layers[0].remove_bound("xy_err_nm")
    session.set_locs(table(1), undoable=False)
    ranges = session.layers[0].ranges
    assert ranges["photons"] == (300.0, None)
    assert "xy_err_nm" not in ranges          # removed stays removed


def test_a_column_the_last_table_lacked_gets_the_default_filter():
    from smappy.session import DEFAULT_BOUNDS
    session = Session(table(0))
    t = table(1)
    columns = {c: np.asarray(t[c]) for c in t.columns}
    columns["z_nm"] = np.zeros(len(t), np.float32)
    columns["sigma_nm"] = np.full(len(t), 150, np.float32)
    session.set_locs(Localizations(columns, {"units": "nm"}), undoable=False)
    assert session.layers[0].ranges["z_nm"] == DEFAULT_BOUNDS["z_nm"]
    assert "sigma_nm" not in session.layers[0].ranges     # the 2D default


def test_a_gui_files_filters_start_the_first_layer_and_new_ones():
    session = Session(table(0))
    session.apply_default_filters({"photons": (800.0, None)})
    assert session.layers[0].ranges == {"photons": (800.0, None)}
    assert session.add_layer().ranges == {"photons": (800.0, None)}


def test_a_bounded_field_without_a_quick_button_gets_one_until_the_bound_goes(app):
    from smappy.gui.render_tab import RenderTab
    from smappy.gui.widgets import CONTROL_WIDTH
    base, rng = table(0), np.random.default_rng(0)
    columns = {name: np.asarray(base[name]) for name in base}
    columns["a_rather_long_column_name"] = rng.uniform(0, 1, len(base))
    session = Session(Localizations(columns, {"units": "nm"}))
    tab = RenderTab(session)
    name = "a_rather_long_column_name"
    assert name not in tab.filter.quick
    tab.filter._select(name)
    tab.filter._apply(0.2, None)
    button = tab.filter.quick[name]
    assert button.toolTip().startswith(f"{name};") and button.isChecked()
    assert tab.filter.minimumSizeHint().width() <= CONTROL_WIDTH
    tab.filter._on_bound_link(f"remove:{name}")
    assert name not in tab.filter.quick
    assert "photons" in tab.filter.quick          # the usual ones stay


def two_files_together():
    """Two files in one table, every layer showing both."""
    session = Session()
    session.add_file(table(0), FileInfo("a.hdf5", "/a.hdf5", "smappy"))
    session.add_file(table(1), FileInfo("b.hdf5", "/b.hdf5", "smappy"), append=True)
    return session


def test_one_bound_goes_to_every_other_layer_and_their_other_bounds_stay():
    """*Copy the bound on x to every layer*: that bound, inverted as it is,
    on each other layer of localizations; not a link, and not their filters."""
    session = two_files_together()
    session.add_layer(like=0)
    session.add_layer(like=0)
    first, second, third = session.layers
    first.set_bound("photons", 200.0, 800.0, invert=True)
    second.set_bound("xy_err_nm", None, 20.0)
    third.set_bound("photons", 300.0, None)

    assert session.bound_to_every_layer(0, "photons") == 2
    for layer in (second, third):
        assert layer.ranges["photons"] == (200.0, 800.0)
        assert "photons" in layer.inverted
    assert second.ranges["xy_err_nm"] == (None, 20.0)
    assert session.bound_to_every_layer(0, "photons") == 0   # nothing left to do

    # a bound this layer does not have is taken off the others
    first.remove_bound("photons")
    assert session.bound_to_every_layer(0, "photons") == 2
    assert all("photons" not in layer.ranges for layer in session.layers)

    first.set_bound("photons", 250.0, None)        # a copy, not a link
    assert "photons" not in second.ranges


def test_the_files_of_one_layer_or_one_file_go_to_every_layer_of_localizations():
    session = two_files_together()
    session.add_layer(like=0)
    from smappy.images import ImageData
    image = session.add_image(ImageData(np.ones((5, 5), np.float32), 100.0))
    seen = []
    session.on_change(seen.append)
    first, second = (layer for layer in session.layers if not layer.is_image)

    first.set_files([0, 1])
    second.set_files([0])
    assert session.bound_to_every_layer(0, "filenumber") == 1
    assert second.files == [0, 1]
    assert "layer" in seen

    assert session.files_in_every_layer([1]) == 2
    assert first.files == second.files == [1]
    assert image.is_image                           # and image layers have no files
    assert session.files_in_every_layer(None) == 2
    assert first.files is None


def test_alt_click_on_a_file_shows_only_it_in_every_layer_without_ticking_it(app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from smappy.gui.render_tab import RenderTab
    session = two_files_together()
    session.add_layer(like=0)
    for layer in session.layers:
        layer.set_files([0, 1])
    tab = RenderTab(session)
    tab.resize(400, 900)
    tab.show()
    tab.filter._select("filenumber")
    files = tab.filter.files
    assert files.isVisible() and files.count() == 2
    second = files.item(1)
    QTest.mouseClick(files.viewport(), Qt.LeftButton, Qt.AltModifier,
                     files.visualItemRect(second).center())
    assert [layer.files for layer in session.layers] == [[1], [1]]
    ticks = [files.item(i).checkState() for i in range(files.count())]
    assert ticks == [Qt.Unchecked, Qt.Checked]
    tab.close()


def test_the_attribute_menu_offers_the_bound_to_every_layer_only_with_another_layer(app):
    from PySide6.QtWidgets import QMenu

    from smappy.gui.render_tab import RenderTab
    session = two_files_together()
    tab = RenderTab(session)

    def offered():
        menu = QMenu()
        tab.filter._add_every_layer_action(menu)
        return [a.text() for a in menu.actions()], menu

    tab.filter._select("photons")
    tab.filter._apply(200.0, None)
    assert offered()[0] == []                       # one layer: nowhere to copy to
    session.add_layer(like=0)
    session.layers[1].remove_bound("photons")
    texts, menu = offered()
    assert texts == ["Copy the bound on photons to every layer"]
    menu.actions()[0].trigger()
    assert session.layers[1].ranges["photons"] == (200.0, None)

    tab.filter._select("filenumber")
    assert offered()[0] == ["Show this layer's files in every layer"]


def test_a_quick_buttons_right_click_offers_its_own_bound_to_every_layer(app, monkeypatch):
    """The right-click of *channel* or *precision* is the menu of that
    attribute, whichever the drop-down shows."""
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QMenu

    from smappy.gui import attribute_menu
    from smappy.gui.render_tab import RenderTab
    session = two_files_together()
    session.add_layer(like=0)
    tab = RenderTab(session)
    tab.filter._select("photons")
    session.layers[0].set_bound("xy_err_nm", None, 15.0)
    session.layers[1].remove_bound("xy_err_nm")
    offered = []

    def fake(session, column, parent, at, before=None):
        menu = QMenu()
        before(menu)
        offered.append((column, [a.text() for a in menu.actions()]))
        menu.actions()[0].trigger()

    monkeypatch.setattr(attribute_menu, "show_menu", fake)
    tab.filter.quick["xy_err_nm"].customContextMenuRequested.emit(QPoint(1, 1))
    assert offered == [("xy_err_nm", ["Copy the bound on xy_err_nm to every layer"])]
    assert session.layers[1].ranges["xy_err_nm"] == (None, 15.0)
