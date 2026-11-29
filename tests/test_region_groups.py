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
    session, project = chained()
    groups = project.groups()
    assert [(g.name, g.labels) for g in groups] == [("Unsaved chain", ["Drop", "Count"])]
    assert groups[0].rois == list(project.rois)
    assert groups[0].mark == "Unsaved chain / each"


def test_a_group_is_drawn_again_with_its_runs_steps_in_order():
    session, project = chained()
    first = next(iter(project.rois))
    browse = project.browse_steps(first)
    assert [b.name for b in browse] == ["", "Unsaved chain"]
    mine = browse[1]
    assert [s.label for s in mine.steps] == ["Drop", "Count"]
    record, results, updated = project.evaluate_one(
        first, steps=mine.steps, reuse=True, force=["Count"], run="forced")
    # Count ran again on what Drop left, so its number is the stored one
    n = results["Count"].values["n"]
    assert n == project.tables["Count"].entry(first)["values"]["n"] and updated == []


def test_a_step_of_the_projects_own_is_not_shown_in_a_group_too():
    session, project = chained()
    project.block = Block(steps=[Step(plugin="Test/Block/Count", label="Count")],
                          regions="rois")
    assert [g.labels for g in project.groups()] == [["Drop"]]


def test_a_moved_roi_shows_its_group_stale_until_the_group_is_measured_again():
    session, project = chained()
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
    session, project = chained()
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
    session, project = chained()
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
    session, project = chained()
    group = project.groups()[0]
    assert project.drawn(group) == ["Drop", "Count"]          # every one at first
    project.set_drawn(group.name, ["Count"])
    project.from_dict(project.to_dict())
    group = project.groups()[0]
    assert project.drawn(group) == ["Count"]
    first = next(iter(project.rois))
    assert project.browse_steps(first)[1].labels == ["Count"]


def test_a_group_added_to_the_per_region_steps_is_the_projects_own():
    session, project = chained()
    project.block = Block(regions="rois")
    group = project.groups()[0]
    added, skipped = project.adopt_group(group)
    assert added == ["Drop", "Count"] and skipped == []
    assert project.groups() == []
    first = next(iter(project.rois))
    states = project.latest(first)[1]
    assert states["Drop"] == states["Count"] == "current"     # nothing to run again


def test_a_group_is_not_added_to_steps_that_repeat_over_an_id_column():
    import pytest
    session, project = chained()
    project.block = Block(regions="cluster_id")
    with pytest.raises(ValueError, match="for each"):
        project.adopt_group(project.groups()[0])
