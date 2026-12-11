"""Walking down the ROI list and seeing what the evaluators drew.

An evaluator's numbers land in a row of the site table; what it *draws* had
nowhere to go, and a figure per ROI would bury the screen after five clicks.
So each plot gets one window, which the next ROI redraws -- which is what makes
two sites comparable at all.
"""
import numpy as np
import pytest

from smappy.locs import Localizations                                  # noqa: E402
from smappy.plugins import Plugin, Result, param                       # noqa: E402
from smappy.chain import Block                                         # noqa: E402
from smappy.roi_manager import pipeline as pipeline_module             # noqa: E402
from smappy.session import Session                                     # noqa: E402

from dataclasses import dataclass                                      # noqa: E402
from test_roi_session import rois_of                          # noqa: E402


@dataclass
class DrawingSettings:
    bins: int = param(4, label="bins", min=1)


class Drawing(Plugin):
    """An evaluator with a figure, which the shipped ones do not have."""
    changes_locs = False
    name = "Drawing"
    path = "ROIManager/Evaluate/Drawing"
    per_region = True
    Settings = DrawingSettings

    def run(self, ctx, settings):
        x = np.asarray(ctx.selection.apply(ctx.locs)["x_nm"])
        return Result(text=f"{len(x)} localizations",
                      plot=lambda ax: ax.hist(x, bins=settings.bins),
                      plots={"positions": lambda ax: ax.plot(x, x)},
                      values={"n": len(x)}, settings=settings)


class Other(Plugin):
    """A second evaluator with a figure, to watch what the first one costs."""
    changes_locs = False
    name = "Other"
    path = "ROIManager/Evaluate/Other"
    per_region = True
    Settings = DrawingSettings

    def run(self, ctx, settings):
        n = len(ctx.selection)
        return Result(text=f"{n}", plot=lambda ax: ax.bar([0], [n]), values={"n": n})


class Failing(Plugin):
    changes_locs = False
    name = "Failing"
    path = "ROIManager/Evaluate/Failing"
    per_region = True
    Settings = DrawingSettings

    def run(self, ctx, settings):
        raise ValueError("not this site")


class Proposing(Plugin):
    """An evaluator that proposes an angle for its ROI, as Find steps does."""
    changes_locs = False
    name = "Proposing"
    path = "ROIManager/Evaluate/Proposing"
    per_region = True
    Settings = DrawingSettings

    def run(self, ctx, settings):
        return Result(text="", values={"n": len(ctx.selection)},
                      proposals={"angle": 30})


def table(centers, per=10, seed=0):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(cx, 20, per) for cx, _ in centers])
    y = np.concatenate([rng.normal(cy, 20, per) for _, cy in centers])
    n = per * len(centers)
    return Localizations({"x_nm": x, "y_nm": y, "frame": np.arange(n),
                          "photons": np.full(n, 200.0),
                          "xy_err_nm": np.full(n, 11.0)})


def steps(*plugins):
    return [pipeline_module.Step(label=p.name, path=p.path, plugin=p(),
                                 settings=p.Settings())
            for p in plugins]


def a_project():
    project, source = rois_of(table([(0, 0), (1000, 1000)]), filters={})
    project.set_geometry(200)
    rois = [project.add_roi(source.id, center)
            for center in ([0, 0], [1000, 1000])]
    return project, rois


# ----------------------------------------------------------- one ROI at a time

def test_one_roi_hands_back_what_its_evaluators_drew():
    project, rois = a_project()
    record, results, _ = project.evaluate_one(rois[0].id, steps=steps(Drawing))
    assert record["steps"]["Drawing"]["values"] == {"n": 10}
    assert [p.name for p in results["Drawing"].figures()] == ["", "positions"]


def test_looking_at_a_site_records_nothing():
    """A run is a pipeline over every site; clicking down a list is not one."""
    project, rois = a_project()
    project.evaluate_one(rois[0].id, steps=steps(Drawing))
    project.evaluate_one(rois[1].id, steps=steps(Drawing))
    assert project.runs == []
    assert project.results() == []


def test_a_step_that_fails_costs_its_own_figure_and_no_more():
    project, rois = a_project()
    record, results, _ = project.evaluate_one(
        rois[0].id, steps=steps(Failing, Drawing))
    assert results["Failing"] is None
    assert results["Drawing"].figures()
    assert pipeline_module.errors(record) == {"Failing": "ValueError: not this site"}


def test_the_shipped_evaluator_draws_the_distributions_it_counted():
    project, rois = a_project()
    _, results, _ = project.evaluate_one(
        rois[0].id,
        steps=pipeline_module.block_steps(pipeline_module.default_block()))
    figure, = results["Localization Statistics"].figures()

    from matplotlib.figure import Figure
    drawn = Figure()
    figure.draw_into(drawn)
    assert drawn.axes and any("10 localizations" in ax.get_title()
                              for ax in drawn.axes)


def test_the_pipeline_on_the_project_is_what_runs_by_default():
    project, rois = a_project()
    project.block = pipeline_module.default_block()
    record, results, _ = project.evaluate_one(rois[0].id)
    assert "Localization Statistics" in results
    assert record["steps"]["Localization Statistics"]["values"]["n_locs"] == 10


# ------------------------------------------------------------------ the window

@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def a_window(app):
    from smappy.gui.roi_window import ROIManagerWindow
    session = Session(table([(0, 0), (1000, 1000)]))
    session.show_grouped(0, False)
    project = session.rois
    project.set_geometry(200)
    file_id = next(iter(project.sources))
    for center in ([0, 0], [1000, 1000]):
        project.add_roi(file_id, center)
    window = ROIManagerWindow(session)
    return window, project


def two_steps():
    return steps(Drawing, Failing)


def test_the_next_roi_redraws_in_the_window_that_is_already_open(app, monkeypatch):
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, project = a_window(app)
    window.set_plotting(True)
    ids = list(project.rois)
    window.select(ids[0])
    site = window._site
    panes = dict(site.figures["Drawing"].panes)
    assert site.isVisible()
    assert [site.tabs.tabText(i) for i in range(site.tabs.count())] == ["Drawing"]
    assert "ROI 1" in site.windowTitle()

    window.select(ids[1])
    assert site.figures["Drawing"].panes == panes     # the same panes, redrawn
    assert "ROI 2" in site.windowTitle()


def test_every_stale_step_is_measured_but_only_the_open_one_is_drawn(app, monkeypatch):
    """The numbers are what the site table needs; the figures are what is looked
    at, and five evaluators with three figures each is why that is not the same
    thing."""
    monkeypatch.setattr(pipeline_module, "block_steps",
                        lambda block: steps(Drawing, Other))
    window, project = a_window(app)
    window.set_plotting(True)
    window.select(list(project.rois)[0])
    site = window._site
    assert [site.tabs.tabText(i) for i in range(site.tabs.count())] == [
        "Drawing", "Other"]
    assert site.current == "Drawing"
    assert "Drawing, Other measured" in window.status.currentMessage()

    assert site.figures["Drawing"].panes[""].figure.axes      # looked at: drawn
    assert not site.figures["Other"].panes[""].figure.axes    # measured, not drawn

    site.tabs.setCurrentIndex(1)                              # now it is
    assert site.figures["Other"].panes[""].figure.axes


def test_an_evaluator_that_fails_says_so_on_its_tab(app, monkeypatch):
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: two_steps())
    window, project = a_window(app)
    window.set_plotting(True)
    window.select(list(project.rois)[0])
    site = window._site
    assert "not this site" in site.messages["Failing"].text()
    assert site.pages["Failing"].currentWidget() is site.messages["Failing"]


def test_only_the_figure_being_looked_at_is_drawn(app, monkeypatch):
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, project = a_window(app)
    window.set_plotting(True)
    window.select(list(project.rois)[0])
    figures = window._site.figures["Drawing"]
    assert [figures.tabs.tabText(i) for i in range(figures.tabs.count())] == [
        "figure", "positions", "All"]
    assert not figures.panes["positions"].figure.axes     # not looked at yet
    figures.tabs.setCurrentIndex(1)
    assert figures.panes["positions"].figure.axes


def test_a_selected_roi_is_measured_without_drawing_anything(app, monkeypatch):
    """The numbers go to the Regions tab; the window opens only for figures."""
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, project = a_window(app)
    first = list(project.rois)[0]
    window.select(first)
    assert window._site is None
    assert not project.stale_steps(first, steps(Drawing))
    assert "Drawing measured" in window.status.currentMessage()


def test_with_measuring_off_nothing_runs_until_the_plots_are_asked_for(app, monkeypatch):
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, project = a_window(app)
    window.set_measuring(False)
    runs = len(project.runs)
    window.select(list(project.rois)[0])
    assert window._site is None and len(project.runs) == runs


def test_an_added_roi_is_measured_at_once(app, monkeypatch):
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, project = a_window(app)
    window.refresh(files=True)
    window.draft = np.array([500.0, 0.0])
    window._add()
    added = window.active
    assert project.navigation["roi"] == added
    assert not project.stale_steps(added, steps(Drawing))


def test_what_is_current_is_not_measured_again(app, monkeypatch):
    """Scrolling back to a site already measured costs nothing."""
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, project = a_window(app)
    window.set_plotting(True)
    ids = list(project.rois)
    window.select(ids[0])
    window.select(ids[1])
    runs = len(project.runs)
    window.select(ids[0])                             # back again: stored
    assert len(project.runs) == runs                  # nothing new to store
    assert "drawn from the result already stored" in window.status.currentMessage()


def test_with_re_evaluation_off_a_stale_step_is_left_alone(app, monkeypatch):
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: two_steps())
    window, project = a_window(app)
    window.set_plotting(True)
    ids = list(project.rois)
    window.select(ids[0])
    window._site.tabs.setCurrentIndex(1)              # both steps measured
    window._site.tabs.setCurrentIndex(0)
    assert not project.stale_steps(ids[0], two_steps())

    window.set_measuring(False)
    project.move_roi(ids[0], [500, 500])              # everything is stale now
    window.select(ids[0])
    stale = [step.label for step in project.stale_steps(ids[0], two_steps())]
    assert stale == ["Failing"]                       # only the open tab ran
    assert project.navigation["re_evaluate"] is False


def test_an_empty_pipeline_says_so_rather_than_drawing(app):
    window, project = a_window(app)
    window.project.block = Block()
    window.set_plotting(True)
    window.select(list(project.rois)[0])
    assert "no per-region step" in window.status.currentMessage()


def test_the_regions_tab_ticks_are_the_projects_and_drive_the_manager(app):
    """Measuring and drawing are set beside the steps, in the Regions tab, and
    kept with the project."""
    from smappy.gui.roi_tab import ROIHeader
    session = Session(table([(0, 0)]))
    session.show_grouped(0, False)
    header = ROIHeader(session)
    assert header.measure.isChecked() and not header.plot.isChecked()
    header.plot.setChecked(True)               # opens the manager, where ROIs are chosen
    assert header.manager is not None and header.manager.plotting()
    assert session.rois.navigation["plot_evaluation"] is True
    header.measure.setChecked(False)
    assert session.rois.navigation["re_evaluate"] is False
    header.manager._site.close()               # closed by hand: the tick follows
    assert not header.plot.isChecked()
    header.manager.close()


def test_closing_the_site_window_stops_the_drawing(app, monkeypatch):
    """Nobody is looking, so no figure should be computed for it."""
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, project = a_window(app)
    window.set_measuring(False)
    window.set_plotting(True)
    ids = list(project.rois)
    window.select(ids[0])

    window._site.close()
    assert not window.plotting()
    runs = len(project.runs)
    window.select(ids[1])
    assert len(project.runs) == runs


def test_copy_takes_the_roi_pane_and_the_evaluators_figure(app, monkeypatch):
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, project = a_window(app)
    window.show()
    window.set_plotting(True)
    window.select(next(iter(project.rois)))
    app.processEvents()
    # the ROI pane, outlines and all, when the mouse is over none of them
    image = window.clipboard_image()
    pane = window.roi_pane.graphics
    assert (image.width(), image.height()) == (pane.width(), pane.height())
    # the site window: the figure of the evaluator being looked at
    figure = window._site.clipboard_image()
    assert figure is not None and not figure.isNull()
    window._site.close()
    window.close()


def test_the_regions_tab_shows_the_selected_rois_numbers_and_the_picture_goes_there(app):
    """It followed only a measurement: selecting an ROI measured before left
    the table on the last one."""
    from smappy.gui.render_view import RenderView
    from smappy.gui.roi_tab import ROIHeader
    session = Session(table([(0, 0), (1000, 1000)]))
    session.show_grouped(0, False)
    project = session.rois
    project.set_geometry(200)
    file_id = next(iter(project.sources))
    for center in ([0, 0], [1000, 1000]):
        project.add_roi(file_id, center)
    view = RenderView(session)
    header = ROIHeader(session, view)
    header.open_manager()
    link = header.manager.link_2d
    assert link.currentData() == "off"                       # off by default
    link.setCurrentIndex(link.findData("centre"))
    first, second = list(project.rois)
    header.manager.select(first)
    header.manager.select(second)
    header.manager.select(first)                 # measured already: nothing new
    assert header.results.horizontalHeaderItem(0).text() == "ROI 1"
    centre = view.view.viewRect().center()
    assert abs(centre.x()) < 1 and abs(centre.y()) < 1
    header.manager.close()


def test_an_roi_shown_in_the_2d_view_becomes_its_roi_along_its_line_on_its_own_file(app):
    """*shows the ROI*: the 3D view's box follows the 2D view's ROI, so the
    manager's ROI is put there -- a line ROI along its line, as wide as the
    ROI -- and every layer is filtered to the ROI's file (the table's
    0-based `filenumber`, not the list's 1-based count)."""
    from smappy.gui.render_view import RenderView
    from smappy.gui.roi_tab import ROIHeader
    from smappy.io.formats import FileInfo
    from smappy.view3d import Slab
    session = Session()
    session.add_file(table([(0, 0)]), FileInfo("a", "/a.h5", "smappy"))
    session.add_file(table([(0, 0), (1000, 1000)], seed=1),
                     FileInfo("b", "/b.h5", "smappy"), append=True)
    session.show_grouped(0, False)
    project = session.rois
    project.set_geometry(200)
    second = list(project.sources)[1]
    added = project.add_roi(second, [1000, 1000])
    roi_id = added.id
    added.lines["direction"] = [[950.0, 1000.0], [1050.0, 1000.0]]
    view = RenderView(session)
    header = ROIHeader(session, view)
    header.open_manager()
    link = header.manager.link_2d
    link.setCurrentIndex(link.findData("roi"))
    header.manager.select(roi_id)
    roi = session.roi
    assert roi.kind == "line" and roi.width == pytest.approx(200.0)
    assert np.allclose(Slab.from_region(roi, (0, 1)).center[:2], [1000, 1000])
    assert session.slab.angle == pytest.approx(0.0)
    assert all(layer.files == [1] for layer in session.layers if not layer.is_image)
    header.manager.close()


def test_the_figures_show_without_taking_the_keyboard_and_step_with_every_arrow(app, monkeypatch):
    """Stepping the ROIs from the figures, or from the manager, redraws them
    in place: their window shows without activating, so the arrows stay with
    the window they are pressed in; and all four arrows work from it."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QShortcut
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, project = a_window(app)
    window.set_plotting(True)
    site = window._site
    assert site.testAttribute(Qt.WA_ShowWithoutActivating)
    keys = {s.key().toString() for s in site.findChildren(QShortcut)}
    assert {"Up", "Down", "Left", "Right"} <= keys
    ids = list(project.rois)
    window.select(ids[0])
    for shortcut in site.findChildren(QShortcut):
        if shortcut.key().toString() == "Down":
            shortcut.activated.emit()
    assert project.navigation.get("roi") == ids[1]


def test_stepping_the_rois_makes_no_widget_a_window_of_its_own(app, monkeypatch):
    """A widget taken out with `setParent(None)` is a window for a moment; on
    macOS each one deleted handed the keyboard to the main window, so the
    arrows pressed in the ROI manager went there after one step (2026-11: the
    Regions tab's proposal lines, rebuilt for every ROI).  The offscreen
    platform moves no focus, so what is checked is that no widget becomes a
    window while the ROIs are stepped through."""
    from PySide6.QtCore import QEvent, QObject

    from smappy.gui.roi_tab import ROIHeader
    monkeypatch.setattr(pipeline_module, "block_steps",
                        lambda block: steps(Drawing, Proposing))
    session = Session(table([(0, 0), (1000, 1000)]))
    session.show_grouped(0, False)
    project = session.rois
    project.set_geometry(200)
    file_id = next(iter(project.sources))
    for center in ([0, 0], [1000, 1000]):
        project.add_roi(file_id, center)
    header = ROIHeader(session)
    header.plot.setChecked(True)
    manager = header.manager
    ids = list(project.rois)
    manager.select(ids[0])             # the figures made: their toolbars reparent
    app.processEvents()
    assert header.proposals_layout.count() == 1

    windows = []

    class Watch(QObject):
        def eventFilter(self, obj, event):          # noqa: N802 (Qt's name)
            if (event.type() == QEvent.ParentChange and obj.isWidgetType()
                    and obj.isWindow()):
                windows.append(type(obj).__name__)
            return False

    watch = Watch()
    app.installEventFilter(watch)
    try:
        for roi_id in ids[1:] + ids[:1] + ids[1:]:
            manager.select(roi_id)
            app.processEvents()
    finally:
        app.removeEventFilter(watch)
    assert header.proposals_layout.count() == 1      # rebuilt, and still there
    assert not windows
    manager._site.close()
    manager.close()


def test_a_step_added_with_the_figures_open_draws_without_recursing(app, monkeypatch):
    # the tabs rebuilt for the new step each said "shown", and the manager,
    # measuring for it, rebuilt them again before they were stored: a
    # RecursionError and a frozen window when Find steps was added (2026-11)
    import sys
    pipeline = [steps(Drawing)]
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: pipeline[0])
    window, project = a_window(app)
    window.set_plotting(True)
    ids = list(project.rois)
    window.select(ids[0])
    site = window._site
    shown = []
    site.shown.connect(shown.append)
    pipeline[0] = two_steps()
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(400)              # a loop fails at once, not after 1000 levels
    try:
        window.select(ids[1])
    finally:
        sys.setrecursionlimit(limit)
    assert [site.tabs.tabText(i) for i in range(site.tabs.count())] == ["Drawing", "Failing"]
    assert not shown                        # the rebuild said nothing
    assert "ROI 2" in site.windowTitle()


def test_a_draft_is_measured_before_add_and_add_does_not_measure_it_again(app, monkeypatch):
    """With *measure the selected ROI* on a draft's numbers come before *Add*,
    in the Regions tab, so they decide whether it is added; *Add* keeps them
    and runs nothing (Jonas, 2026-11-30)."""
    from smappy.gui.render_view import RenderView
    from smappy.gui.roi_tab import ROIHeader
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    session = Session(table([(0, 0), (1000, 1000)]))
    session.show_grouped(0, False)
    project = session.rois
    project.set_geometry(200)
    file_id = next(iter(project.sources))
    project.add_roi(file_id, [0, 0])
    header = ROIHeader(session, RenderView(session))
    header.open_manager()
    window = header.manager
    window.refresh(files=True)
    tables = {label: dict(t.rows) if hasattr(t, "rows") else None
              for label, t in project.tables.items()}
    window._zoom_clicked(1000.0, 1000.0)
    assert window._draft_timer.isActive()               # measured a moment later
    window._measure_draft()                             # what the timer calls
    assert window.draft_result() is not None
    assert header.results.horizontalHeaderItem(0).text() == "draft, not added"
    shown = {header.results.item(r, 0).text(): header.results.item(r, 1).text()
             for r in range(header.results.rowCount())}
    assert shown == {"n": "10"}
    assert len(project.rois) == 1 and not project.runs    # nothing kept yet
    assert {label: dict(t.rows) if hasattr(t, "rows") else None
            for label, t in project.tables.items()} == tables
    ran = []
    original = project._one_step
    monkeypatch.setattr(project, "_one_step",
                        lambda *a, **k: ran.append(a) or original(*a, **k))
    window._add()
    assert ran == []                                     # the draft's record kept
    assert len(project.rois) == 2
    added = window.active
    assert not project.stale_steps(added, steps(Drawing))
    assert project.entries(added)["Drawing"][0]["values"] == {"n": 10}
    assert header.results.horizontalHeaderItem(0).text() == "ROI 2"
    # moving the draft drops its numbers
    window._zoom_clicked(3000.0, 3000.0)
    assert window.draft_result() is None
    window.close()


def test_each_new_draft_is_drawn_in_the_roi_results_window(app, monkeypatch):
    """With *draw its figures* on, the figures follow the draft as its
    numbers do: clicking one place after another showed the new numbers
    beside the selected ROI's old figures (Jonas, 2026-12-11).  With only
    *draw* ticked a draft is measured too, as a selected ROI is."""
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, _project = a_window(app)
    window.refresh(files=True)
    window.set_measuring(False)
    window.set_plotting(True)
    site = window._site
    centres = []
    for x in (0.0, 1000.0):
        window._zoom_clicked(x, x)
        assert window._draft_timer.isActive()
        window._measure_draft()
        assert "draft, not added" in site.windowTitle()
        axes = site.figures["Drawing"].panes[""].figure.axes
        centres.append(np.mean(axes[0].get_xlim()))
    assert abs(centres[0]) < 200 and abs(centres[1] - 1000) < 200
    window.close()


def test_with_measuring_off_a_draft_is_not_measured(app, monkeypatch):
    monkeypatch.setattr(pipeline_module, "block_steps", lambda block: steps(Drawing))
    window, _project = a_window(app)
    window.refresh(files=True)
    window.set_measuring(False)
    window._zoom_clicked(500.0, 0.0)
    assert not window._draft_timer.isActive()
    window._measure_draft()
    assert window.draft_result() is None
    window.close()
