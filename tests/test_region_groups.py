"""What a chain measured in the ROIs, browsed afterwards: a group per chain
beside the project's own steps (`ROIProject.groups`, `browse_steps`;
docs/region-runs-plan.md)."""
from test_blocks import a_session, block, run, two_rois  # registers Test/Block/*

from smappy.chain import Block, Step


def chained():
    """Two ROIs measured by a chain's block: Drop, then Count on what is left."""
    session = a_session(sizes=(40, 60), noise=0)
    two_rois(session)
    run(session, block({"plugin": "Test/Block/Drop"}, {"plugin": "Test/Block/Count"},
                       regions="rois"))
    return session, session.rois


def test_a_chains_results_are_a_group_named_after_the_chain():
    _session, project = chained()
    groups = project.groups()
    assert [(g.name, g.labels) for g in groups] == [("Unsaved chain", ["Drop", "Count"])]
    assert groups[0].rois == list(project.rois)
    assert groups[0].mark == "Unsaved chain / each"


def test_a_group_is_drawn_again_with_its_runs_steps_in_order():
    _session, project = chained()
    first = next(iter(project.rois))
    browse = project.browse_steps(first)
    assert [b.name for b in browse] == ["", "Unsaved chain"]
    mine = browse[1]
    assert [s.label for s in mine.steps] == ["Drop", "Count"]
    _record, results, updated = project.evaluate_one(
        first, steps=mine.steps, reuse=True, force=["Count"], run="forced")
    # Count ran again on what Drop left, so its number is the stored one
    n = results["Count"].values["n"]
    assert n == project.tables["Count"].entry(first)["values"]["n"] and updated == []


def test_a_step_of_the_projects_own_is_not_shown_in_a_group_too():
    _session, project = chained()
    project.block = Block(steps=[Step(plugin="Test/Block/Count", label="Count")],
                          regions="rois")
    assert [g.labels for g in project.groups()] == [["Drop"]]


def test_a_moved_roi_shows_its_group_stale_until_the_group_is_measured_again():
    _session, project = chained()
    first, second = list(project.rois)
    group = project.groups()[0]
    project.move_roi(first, [5100.0, 5000.0])
    assert project.group_states(first, group) == {"Drop": "stale", "Count": "stale"}
    assert project.group_states(second, group) == {"Drop": "current", "Count": "current"}
    runs = len(project.runs)
    project.measure_group(group)
    assert project.group_states(first, group) == {"Drop": "current", "Count": "current"}
    assert len(project.runs) == runs + 1 and project.runs[-1]["chain"] == group.mark
    assert [g.name for g in project.groups()] == ["Unsaved chain"]     # still one


def test_measuring_one_roi_again_keeps_its_results_in_the_group():
    _session, project = chained()
    first = next(iter(project.rois))
    project.move_roi(first, [5100.0, 5000.0])
    mine = project.browse_steps(first)[1]
    project.evaluate_one(first, steps=mine.steps, reuse=True, store=True,
                         labels=mine.owned, mark=mine.mark)
    assert project.runs[-1]["scope"] == "site"
    groups = project.groups()
    assert [g.name for g in groups] == ["Unsaved chain"]
    assert project.group_states(first, groups[0]) == {"Drop": "current",
                                                      "Count": "current"}


def test_a_group_measured_again_stores_only_its_own_results():
    _session, project = chained()
    project.block = Block(steps=[Step(plugin="Test/Block/Count", label="Count",
                                      values={})], regions="rois")
    first = next(iter(project.rois))
    own_row = dict(project.tables["Count"].entry(first))
    group = project.groups()[0]
    assert group.labels == ["Drop"]
    project.move_roi(first, [5100.0, 5000.0])
    project.measure_group(group)
    assert project.tables["Count"].entry(first) == own_row     # the project's, untouched


def test_the_draw_ticks_are_kept_with_the_project_by_the_groups_name():
    _session, project = chained()
    group = project.groups()[0]
    assert project.drawn(group) == ["Drop", "Count"]          # every one at first
    project.set_drawn(group.name, ["Count"])
    project.from_dict(project.to_dict())
    group = project.groups()[0]
    assert project.drawn(group) == ["Count"]
    first = next(iter(project.rois))
    assert project.browse_steps(first)[1].labels == ["Count"]


def test_a_group_added_to_the_per_region_steps_is_the_projects_own():
    _session, project = chained()
    project.block = Block(regions="rois")
    group = project.groups()[0]
    added, skipped = project.adopt_group(group)
    assert added == ["Drop", "Count"] and skipped == []
    assert project.groups() == []
    first = next(iter(project.rois))
    states = project.latest(first)[1]
    assert states["Drop"] == states["Count"] == "current"     # nothing to run again


def test_a_group_is_not_added_to_steps_that_repeat_over_an_id_column():
    _session, project = chained()
    project.block = Block(regions="cluster_id")
    with pytest.raises(ValueError, match="for each"):
        project.adopt_group(project.groups()[0])


# ------------------------------------------------------------------ the GUI

import numpy as np                                               # noqa: E402

from smappy.plugins import Plugin, Result, register             # noqa: E402

import pytest                                                    # noqa: E402

DRAWN = "Drawn · Unsaved chain"


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@register("Test/Groups/Drawn")
class Drawn(Plugin):
    """Draws what is left in its region, as a corner count would."""
    per_region = True
    changes_locs = False

    def run(self, ctx, settings):
        x = np.asarray(ctx.locs["x_nm"])
        return Result(values={"left": len(x)}, plot=lambda ax: ax.hist(x))


def a_header(app):
    from smappy.gui.roi_tab import ROIHeader
    session = a_session(sizes=(40, 60), noise=0)
    two_rois(session)
    run(session, block({"plugin": "Test/Block/Drop"}, {"plugin": "Test/Groups/Drawn"},
                       regions="rois"))
    header = ROIHeader(session)
    return session, session.rois, header


def tabs(site):
    return [site.tabs.tabText(i) for i in range(site.tabs.count())]


def test_after_a_chain_stepping_to_an_roi_draws_the_chains_step_in_a_tab(app):
    _session, project, header = a_header(app)
    header.plot.setChecked(True)                   # opens the manager
    manager = header.manager
    first = next(iter(project.rois))
    manager.select(first)
    site = manager._site
    assert DRAWN in tabs(site) and "Drop · Unsaved chain" in tabs(site)
    runs = len(project.runs)
    site.tabs.setCurrentIndex(tabs(site).index(DRAWN))
    assert site.figures[DRAWN].panes[""].figure.axes          # drawn
    assert len(project.runs) == runs                          # and nothing stored
    # the group in the Regions tab, with its steps' states for the ROI
    shown = header.groups._groups["Unsaved chain"]
    assert not header.groups.isHidden()
    assert shown.section.button.text() == "From Unsaved chain · 2 ROIs"
    assert shown.states["Drawn"].text() == "current"
    # unticked, its tab goes
    shown.ticks["Drawn"].setChecked(False)
    assert DRAWN not in tabs(site) and project.navigation["draw"]["Unsaved chain"] == ["Drop"]
    site.close()
    manager.close()


def test_measure_this_roi_measures_a_chains_stale_results_too(app):
    _session, project, header = a_header(app)
    first = next(iter(project.rois))
    project.move_roi(first, [5100.0, 5000.0])
    project.navigation["roi"] = first
    header.refresh()
    shown = header.groups._groups["Unsaved chain"]
    assert shown.states["Drawn"].text() == "out of date"
    assert shown.section.button.text().endswith("· 2 stale")
    header.measure_selected()
    assert shown.states["Drawn"].text() == "current"
    header.manager.close()


def test_a_groups_buttons_measure_it_and_make_its_steps_the_projects(app):
    _session, project, header = a_header(app)
    first = next(iter(project.rois))
    project.move_roi(first, [5100.0, 5000.0])
    header.groups.measure_all("Unsaved chain")
    group = project.groups()[0]
    assert project.group_states(first, group) == {"Drop": "current", "Drawn": "current"}
    assert "2 ROIs measured" in header.groups.status.text()
    header.groups.adopt("Unsaved chain")
    titles = [step.title() for step in project.block.steps]
    assert titles[-2:] == ["Drop", "Drawn"]
    assert project.groups() == [] and header.groups.isHidden()
    # the panel shows them as the project's own steps
    assert [s.title() for s in header.steps.block().steps][-2:] == ["Drop", "Drawn"]
