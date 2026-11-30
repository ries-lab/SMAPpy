"""What is still current, per step: the data *and* the parameters.

A record used to carry one signature over the ROI's inputs, so editing an
evaluator's parameter left every stored number looking perfectly up to date --
the one case where being out of date matters most.  Now every step carries its
own, and the two things that go out of date do so independently: an ROI that
moves invalidates all of its steps, an evaluator that is edited invalidates
that evaluator over every ROI.
"""
import numpy as np
import pytest

from smappy.locs import Localizations                                  # noqa: E402
from smappy.roi_manager import pipeline as pipeline_module             # noqa: E402
from smappy.chain import Block, Step as ChainStep                      # noqa: E402
from test_roi_session import rois_of                          # noqa: E402

STATISTICS = "Analysis/Measure/Localization Statistics"


def table(centers, per=4, seed=0):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(c, 5, per) for c in centers])
    n = per * len(centers)
    return Localizations({"x_nm": x, "y_nm": np.zeros(n), "frame": np.arange(n),
                          "photons": np.full(n, 200.0),
                          "xy_err_nm": np.full(n, 11.0)})


def a_project(rois=(0, 1000)):
    project, source = rois_of(table(rois), filters={})
    project.set_geometry(200)
    for center in rois:
        project.add_roi(source.id, [center, 0])
    project.block = Block(steps=[ChainStep(plugin=STATISTICS)])
    return project, list(project.rois)


def states(project, roi_id):
    return {label: state for label, (_, state) in project.entries(roi_id).items()}


# ---------------------------------------------------------- what goes stale

def test_an_edited_parameter_makes_the_stored_numbers_out_of_date():
    project, ids = a_project()
    project.evaluate()
    assert states(project, ids[0]) == {"Localization Statistics": "current"}
    assert len(project.results()) == 2

    project.block.steps[0].values = {"bins": 50}
    assert states(project, ids[0]) == {"Localization Statistics": "stale"}
    assert set(project.needs_evaluation()) == set(ids)
    # the numbers stay in the site table until they are replaced: still true
    # of the ROIs, and saying which settings made them
    assert len(project.results()) == 2
    made = project.evaluation_steps("Localization Statistics")
    assert len(made) == 1 and made[0]["parameters"]["bins"] != 50
    project.evaluate()
    assert project.evaluation_steps("Localization Statistics")[0]["parameters"]["bins"] == 50


def test_renaming_a_step_does_not_invalidate_anything():
    """The label names the columns; it is not part of the measurement."""
    project, ids = a_project()
    project.evaluate()
    project.block.steps[0].label = "precision"
    assert states(project, ids[0]) == {"precision": "current"}
    assert len(project.results()) == 2


def test_moving_an_roi_invalidates_that_roi_and_no_other():
    project, ids = a_project()
    project.evaluate()
    project.move_roi(ids[0], [500, 0])
    assert states(project, ids[0]) == {"Localization Statistics": "stale"}
    assert states(project, ids[1]) == {"Localization Statistics": "current"}
    assert project.needs_evaluation() == [ids[0]]


def test_a_step_that_was_never_run_is_missing_rather_than_stale():
    project, ids = a_project()
    assert states(project, ids[0]) == {"Localization Statistics": "missing"}
    assert project.latest(ids[0])[0] is None


# ------------------------------------------------------- running only those

def test_two_steps_go_stale_one_at_a_time():
    project, ids = a_project()
    project.block.steps.append(ChainStep(plugin=STATISTICS, label="photons"))
    project.evaluate()
    assert states(project, ids[0]) == {"Localization Statistics": "current", "photons": "current"}

    project.block.steps[1].values = {"bins": 50}
    assert states(project, ids[0]) == {"Localization Statistics": "current", "photons": "stale"}


def test_re_evaluating_runs_the_stale_step_and_copies_the_rest_forward():
    project, ids = a_project()
    project.block.steps.append(ChainStep(plugin=STATISTICS, label="photons"))
    project.evaluate()
    before = project.tables["Localization Statistics"].entry(ids[0])
    photons = project.tables["photons"].entry(ids[0])

    project.block.steps[1].values = {"bins": 50}
    run = project.evaluate(reuse=True)
    after = run["records"][ids[0]]["steps"]
    assert after["Localization Statistics"] == before           # copied, not run again
    assert after["photons"]["signature"] != photons["signature"]  # run again
    assert after["photons"]["values"]["precision_mean_nm"] == 11.0
    assert not project.needs_evaluation()
    assert len(project.results()) == 2


def test_one_site_reuses_what_is_current_and_says_what_it_ran():
    """A list is scrolled through without recomputing what has not changed."""
    project, ids = a_project()
    project.evaluate()
    record, results, _ = project.evaluate_one(ids[0], reuse=True)
    assert results["Localization Statistics"] is None           # kept, so nothing to draw
    assert record["steps"]["Localization Statistics"]["values"]["n_locs"] == 4

    project.block.steps[0].values = {"bins": 50}
    record, results, _ = project.evaluate_one(ids[0], reuse=True)
    assert results["Localization Statistics"] is not None       # stale, so it ran
    assert record["steps"]["Localization Statistics"]["values"]["precision_mean_nm"] == 11.0


def test_a_figure_can_be_asked_for_even_when_the_numbers_are_current():
    """A plot is a closure; nothing stored brings it back, so it re-runs."""
    project, ids = a_project()
    project.evaluate()
    _, results, _ = project.evaluate_one(ids[0], reuse=True, force=["Localization Statistics"])
    assert results["Localization Statistics"].figures()


def test_what_a_site_re_evaluation_stores_makes_it_current():
    project, ids = a_project()
    project.evaluate()
    project.block.steps[0].values = {"bins": 50}
    assert project.needs_evaluation() == list(ids)

    project.evaluate_one(ids[0], reuse=True, store=True)
    assert project.needs_evaluation() == [ids[1]]  # only the one looked at
    assert states(project, ids[0]) == {"Localization Statistics": "current"}
    assert project.runs[-1]["scope"] == "site"     # honest about what it was

    project.evaluate_one(ids[0], reuse=True, store=True)
    assert len(project.runs) == 2                  # nothing ran, nothing stored


def test_a_pipeline_nobody_stored_is_read_back_from_the_run():
    """A script that hands its steps to `evaluate` still gets its results."""
    project, ids = a_project()
    project.block = Block(steps=[])
    steps = pipeline_module.block_steps(Block(steps=[ChainStep(plugin=STATISTICS)]))
    project.evaluate(steps=steps)
    assert len(project.results()) == 2
    assert states(project, ids[0]) == {"Localization Statistics": "current"}


def test_the_region_steps_re_run_only_what_changed(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from smappy.gui.region_steps import RegionSteps
    from smappy.session import Session
    QApplication.instance() or QApplication([])

    session = Session(table([0, 1000]))
    session.show_grouped(0, False)
    project = session.rois
    project.set_geometry(200)
    file_id = next(iter(project.sources))
    for center in (0, 1000):
        project.add_roi(file_id, [center, 0])
    project.block = Block(steps=[ChainStep(plugin=STATISTICS)])

    window = RegionSteps(session)
    assert "2 ROI(s) to measure" in window.status.text()
    window.run()
    assert not project.needs_evaluation()
    window.refresh_counts()
    assert "every ROI is up to date" in window.status.text()

    # an edited parameter reaches the project as it is typed
    window.panel.form.set_values({"for_each_roi.localization_statistics.bins": 50})
    assert project.block.steps[0].values["bins"] == 50
    assert "2 ROI(s) to measure" in window.status.text()
    window.run()
    assert not project.needs_evaluation()


# ------------------------------------------------- a draft, before Add

def test_a_draft_is_measured_without_storing_and_add_keeps_what_it_measured():
    project, ids = a_project(rois=(0, 1000, 2000))
    source = project.rois[ids[0]].file_id
    project.rois.pop(ids[2])                         # the third place, not yet an ROI
    tables, numbers = dict(project.tables), project.next_number
    draft = project.draft_roi(source, [2000, 0])
    record, results = project.measure_draft(draft)
    values = record["steps"]["Localization Statistics"]["values"]
    assert values and results["Localization Statistics"] is not None
    # nothing kept: no ROI, no table, no number used, no run logged
    assert draft.id not in project.rois and project.tables == tables
    assert project.next_number == numbers and not project.runs
    # added where it was drafted, the draft's record is its result: current,
    # so selecting it runs nothing
    roi = project.add_roi(source, [2000, 0])
    assert project.adopt_draft(roi.id, record) == ["Localization Statistics"]
    assert states(project, roi.id) == {"Localization Statistics": "current"}
    _, _, ran = project.evaluate_one(roi.id, reuse=True, store=True)
    assert ran == []
    assert project.entries(roi.id)["Localization Statistics"][0]["values"] == values


def test_a_draft_record_is_not_kept_for_an_roi_added_elsewhere():
    project, ids = a_project()
    source = project.rois[ids[0]].file_id
    record, _ = project.measure_draft(project.draft_roi(source, [0, 0]))
    moved = project.add_roi(source, [300, 0])
    assert project.adopt_draft(moved.id, record) == []
    assert states(project, moved.id) == {"Localization Statistics": "missing"}
