"""The filter's histogram: drawn over the bulk, and a drag moves one bound."""
import numpy as np
import pytest

from smappy.filter import histogram_range
from smappy.locs import Localizations


def test_the_histogram_spans_the_bulk_of_a_long_tailed_precision():
    rng = np.random.default_rng(0)
    err = np.concatenate([rng.normal(5, 1, 9500), rng.uniform(30, 400, 500)])
    lo, hi = histogram_range(err)
    assert hi < 20                       # the 99th percentile is ~ 360
    assert lo < 3


def test_a_symmetric_column_keeps_its_percentiles():
    x = np.random.default_rng(0).uniform(0, 10_000, 10_000)
    lo, hi = histogram_range(x)
    assert lo == pytest.approx(100, abs=30) and hi == pytest.approx(9900, abs=30)


def test_a_column_of_one_value_still_gets_a_span():
    lo, hi = histogram_range(np.ones(100))
    assert hi > lo


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_dragging_one_end_keeps_a_bound_beyond_the_histogram_at_the_other(app):
    from smappy.gui.render_tab import FilterWidget
    from smappy.session import Session
    rng = np.random.default_rng(0)
    n = 5000
    session = Session(Localizations({
        "x_nm": rng.uniform(0, 1e4, n), "y_nm": rng.uniform(0, 1e4, n),
        "frame": np.arange(n), "photons": rng.uniform(100, 900, n),
        "xy_err_nm": np.concatenate([rng.normal(5, 1, n - 250),
                                     rng.uniform(30, 400, 250)])}, {"units": "nm"}))
    layer = session.layers[0]
    layer.set_bound("xy_err_nm", None, 25.0)
    widget = FilterWidget(session)
    widget.bind(layer)
    widget._select("xy_err_nm")
    widget._show_field()
    _, edges = widget._histogram("xy_err_nm")
    assert edges[-1] < 25                          # the bound is off the histogram
    widget.region.setRegion((3.0, widget.region.getRegion()[1]))
    widget._on_region()
    assert layer.filter.ranges["xy_err_nm"] == (3.0, 25.0)
    widget.region.setRegion((edges[0] - 1, widget.region.getRegion()[1]))
    widget._on_region()                            # dragged to the edge: no bound
    assert layer.filter.ranges["xy_err_nm"] == (None, 25.0)


def test_every_bound_of_the_layer_is_listed_and_its_cross_removes_it(app):
    """A bound on a field that is not on show was a dot in a drop-down; a
    sparse picture should say why without a hunt."""
    from smappy.gui.render_tab import FilterWidget
    from smappy.session import Session
    rng = np.random.default_rng(1)
    n = 2000
    session = Session(Localizations({
        "x_nm": rng.uniform(0, 1e4, n), "y_nm": rng.uniform(0, 1e4, n),
        "frame": np.arange(n), "photons": rng.uniform(100, 900, n),
        "xy_err_nm": rng.uniform(2, 40, n)}, {"units": "nm"}))
    layer = session.layers[0]
    layer.set_bound("xy_err_nm", None, 25.0)
    layer.set_bound("photons", 200.0, None)
    widget = FilterWidget(session)
    widget.bind(layer)
    widget._select("frame")
    text = widget.bounds_line.text()
    assert "xy_err_nm ≤ 25" in text and "photons ≥ 200" in text

    widget._on_bound_link("edit:photons")
    assert widget.current_field() == "photons"
    widget._on_bound_link("remove:xy_err_nm")
    assert "xy_err_nm" not in layer.ranges or layer.ranges["xy_err_nm"] == (None, None)
    assert "xy_err_nm" not in widget.bounds_line.text()


def test_the_status_says_how_much_the_filters_hide(app):
    from smappy.gui.app import ControlWindow, RenderWindow
    from smappy.session import Session
    rng = np.random.default_rng(2)
    n = 1000
    session = Session(Localizations({
        "x_nm": rng.uniform(0, 1e4, n), "y_nm": rng.uniform(0, 1e4, n),
        "frame": np.arange(n),
        "xy_err_nm": np.r_[np.full(750, 10.0), np.full(250, 50.0)]}, {"units": "nm"}))
    render = RenderWindow(session)
    control = ControlWindow(session, render)
    try:
        layer = session.layers[0]
        layer.set_bound("xy_err_nm", None, 25.0)
        assert "filters hide" in control._shown_text()
        layer.remove_bound("xy_err_nm")
        assert "filters hide" not in control._shown_text()
    finally:
        control.close()
        render.close()


def test_the_histogram_is_of_the_files_the_layer_shows(app):
    """Six files open, one ticked: the frame histogram had steps where the
    other files' movies ended."""
    from smappy.gui.render_tab import FilterWidget
    from smappy.session import Session
    rng = np.random.default_rng(3)
    n = 4000
    short = np.r_[np.zeros(n // 2), np.ones(n // 2)]       # file 1 ends early
    frame = np.where(short == 0, rng.integers(0, 10_000, n), rng.integers(0, 2_000, n))
    session = Session(Localizations({
        "x_nm": rng.uniform(0, 1e4, n), "y_nm": rng.uniform(0, 1e4, n),
        "frame": frame, "filenumber": short}, {"units": "nm"}))
    layer = session.layers[0]
    widget = FilterWidget(session)
    widget.bind(layer)
    counts, _ = widget._histogram("frame")
    assert counts.sum() >= n * 0.9                          # both files
    layer.set_files([1])
    counts, edges = widget._histogram("frame")
    assert counts.sum() <= n // 2
    assert edges[-1] < 2_500                                # file 0's long movie gone



def test_the_line_is_what_the_other_bounds_keep_at_the_bars_height(app):
    from smappy.gui.render_tab import FilterWidget, kept_line
    from smappy.session import Session
    rng = np.random.default_rng(4)
    n = 20_000
    photons = rng.uniform(0, 1000, n)
    session = Session(Localizations({
        "x_nm": rng.uniform(0, 1e4, n), "y_nm": rng.uniform(0, 1e4, n),
        "frame": np.arange(n), "photons": photons}, {"units": "nm"}))
    layer = session.layers[0]
    widget = FilterWidget(session)
    widget.bind(layer)
    widget._select("frame")
    widget._show_field()
    assert widget._kept("frame") is None and not widget.kept.isVisible()
    layer.set_bound("frame", None, 5000)            # its own bound: no line
    widget._show_field()
    assert widget._kept("frame") is None
    layer.set_bound("photons", 500, None)           # keeps half
    widget._show_field()
    assert widget.kept.isVisible()
    kept = widget._kept("frame")
    _, edges = widget._histogram("frame")
    frame, kept_photons = (np.asarray(layer.locs[c]) for c in ("frame", "photons"))
    want, _ = np.histogram(frame[kept_photons >= 500].astype(float), bins=edges)
    assert np.array_equal(kept, want)
    assert kept.sum() > (photons[:5000] >= 500).sum()   # the frame bound left out
    layer.set_bound("photons", 980, None)           # keeps 2 %: still the bars' height
    widget._show_field()
    counts, _ = widget._histogram("frame")
    _, line = widget.kept.getData()
    assert line.max() == pytest.approx(counts.max())
    assert kept_line(np.array([100, 50]), np.array([0, 0])).max() == 0


def test_the_line_takes_the_text_colour_and_follows_a_switch_of_theme(app):
    """An orange line was lost on the light window's grey bars."""
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QPalette
    from smappy.gui import theme
    from smappy.gui.render_tab import FilterWidget
    from smappy.session import Session
    rng = np.random.default_rng(5)
    n = 1000
    session = Session(Localizations({
        "x_nm": rng.uniform(0, 1e4, n), "y_nm": rng.uniform(0, 1e4, n),
        "frame": np.arange(n), "photons": rng.uniform(0, 1000, n)}, {"units": "nm"}))
    widget = FilterWidget(session)
    for name in ("light", "dark"):
        palette = theme.palette_of(name)
        widget.setPalette(palette)
        widget.changeEvent(QEvent(QEvent.PaletteChange))
        assert widget.kept.opts["pen"].color() == palette.color(QPalette.WindowText)
