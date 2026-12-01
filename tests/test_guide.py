"""Guides: the assistant's plan for a task, made by the user step by step
(`smappy/guide.py`, `gui/guide_panel.py`, docs/ai-integration.md)."""
import time
from types import SimpleNamespace

import pytest

from smappy import guide as guides

STATS = "Analysis/Measure/Localization Statistics"
CLUSTERS = "Analysis/Regions/Find clusters"

GUIDE = f"""
title: Clusters in a simulation
description: how many molecules are close together
steps:
  - title: Look at the precision
    plugin: {STATS}
    values: {{bins: 60}}
    why: the cluster radius should be a few times the precision
    good: a median precision of a few nm
    check: precision_median_nm < 1
  - title: Show the picture
    window: Render
    look: whether the structures are sharp
  - title: Find the clusters
    plugin: {CLUSTERS}
    values: {{dbscan.radius_nm: 30}}
    fields: [dbscan.radius_nm]
    needs: [x_nm]
  - title: Count per cluster
    plugin: Analysis/Measure/Region statistics
    needs: [cluster_id]
"""


# ------------------------------------------------------------------ the file

def test_a_guide_reads_back_as_it_was_written_with_where_the_user_is():
    guide = guides.parse(GUIDE)
    assert [s.kind for s in guide.steps] == ["plugin", "look", "plugin", "plugin"]
    assert guide.steps[2].outlined() == ["dbscan.radius_nm"]
    assert guide.steps[0].outlined() == ["bins"]          # by default, the values'
    guide.steps[0].status = "done"
    guide.steps[0].ran_with = {"bins": 80}
    again = guides.Guide.from_dict(guide.to_dict())
    assert again.to_dict() == guide.to_dict()
    assert again.current() == 1
    assert again.steps[0].changed() == {"bins": (60, 80)}


@pytest.mark.parametrize("bad, said", [
    ("title: t\nsteps: []", "needs `steps`"),
    ("steps: [{title: a, plugin: x}]", "needs a `title`"),
    ("title: t\nsteps: [{title: a, plugin: x, window: Render}]", "not plugin and window"),
    ("title: t\nsteps: [{title: a}]", "not none"),
    ("title: t\nsteps: [{title: a, plugin: x, colour: red}]", "no key colour"),
    ("title: t\nsteps: [{title: a, plugin: x, check: 'import os'}]", "the check"),
    ("title: t\nsteps: [{title: a, window: Render, values: {b: 1}}]", "an action takes"),
])
def test_a_guide_that_cannot_be_made_says_why(bad, said):
    with pytest.raises(guides.GuideError, match=said):
        guides.parse(bad)


# ---------------------------------------------------------------- the checks

def test_a_check_passes_fails_or_says_the_result_lacks_a_name():
    numbers = {"drift_max_nm": 12.0, "n_locs": 400}
    assert guides.judge("drift_max_nm < 50", numbers)[0] is True
    passed, said = guides.judge("drift_max_nm < 10 and n_locs > 100", numbers)
    assert passed is False and "drift_max_nm = 12" in said
    passed, said = guides.judge("precision_nm < 5", numbers)
    assert passed is None and "no precision_nm" in said and "drift_max_nm" in said
    assert guides.judge("", numbers) == (None, "")


def test_a_results_numbers_are_its_values_and_the_scalars_of_its_data():
    result = SimpleNamespace(values={"n_corners": 7}, text="",
                             data={"sigma": 3.5, "arr": [1, 2], "fit": {"a": 1.0, "b": "x"}})
    assert guides.numbers_of(result) == {"n_corners": 7, "sigma": 3.5, "fit.a": 1.0,
                                         "fit.b": "x"}


def test_a_step_says_which_step_makes_what_it_needs():
    guide = guides.parse(GUIDE)
    have = ["x_nm", "y_nm"]
    assert guide.missing(2, have) == []
    said = guide.missing(3, have)
    assert len(said) == 1 and "`cluster_id`" in said[0] and "steps 1, 3" in said[0]
    for s in guide.steps[:3]:
        s.status = "done"
    guide.steps[2].made = ["cluster_id", "n_in_cluster"]
    said = guide.missing(3, have)
    assert "step 3 (Find the clusters) made" in said[0]


# ---------------------------------------------------------------- as a chain

def test_a_finished_guide_is_a_chain_of_its_plugins_with_the_values_they_ran_with():
    from smappy.batch import validate_chain
    guide = guides.parse(GUIDE)
    guide.steps[2].status, guide.steps[2].ran_with = "done", {"dbscan.radius_nm": 25.0}
    guide.steps[3].status = "skipped"
    spec = guide.to_chain("my clusters")
    assert [s.plugin for s in spec.steps] == [STATS, CLUSTERS]
    assert spec.steps[0].values == {"bins": 60}                 # never run: suggested
    assert spec.steps[1].values == {"dbscan.radius_nm": 25.0}   # as it ran
    assert spec.path == "Analysis/Chains/my clusters"
    assert "Show the picture" in spec.description               # done by hand, said
    _, problems = validate_chain(spec)
    assert not [p for p in problems if p.level == "error"]


# ------------------------------------------------------------ the assistant

class Shown:
    """The GUI's guides, as `GuideControls` offers them to the assistant."""
    def __init__(self):
        self.guide = None

    def show(self, guide):
        self.guide = guide

    def current(self):
        return self.guide


def assistant(tmp_path):
    from smappy.assistant.tools import Assistant
    return Assistant(mode="suggest", output=tmp_path, knowledge_folder=tmp_path / "kb")


def test_headless_there_is_no_guide_to_write(tmp_path):
    tools = assistant(tmp_path).tools()
    assert "write_guide" not in tools and "read_guide" not in tools


def test_write_guide_shows_it_in_suggest_mode_and_read_guide_says_where_the_user_is(tmp_path):
    a = assistant(tmp_path)
    a.guides = Shown()
    answer = a.call("write_guide", {"guide": GUIDE})
    assert answer["shown"] == "Clusters in a simulation" and answer["steps"] == 4
    assert not a.proposals                                   # nothing proposed
    guide = a.guides.guide
    guide.steps[0].status = "done"
    guide.steps[0].ran_with = {"bins": 50, "source": "selection"}
    state = a.call("read_guide")
    assert state["current"] == 2 and not state["finished"]
    assert state["steps"][0]["changed_by_user"] == {"bins": {"suggested": 60, "ran": 50}}


def test_a_guide_naming_what_a_plugin_lacks_is_refused_with_the_step(tmp_path):
    from smappy.assistant.tools import ToolError
    a = assistant(tmp_path)
    a.guides = Shown()
    bad = GUIDE.replace("dbscan.radius_nm: 30", "dbscan.radius: 30")
    with pytest.raises(ToolError, match=r"step 3 \(Find the clusters\)"):
        a.call("write_guide", {"guide": bad})
    bad = GUIDE.replace("fields: [dbscan.radius_nm]", "fields: [radius]")
    with pytest.raises(ToolError, match="no field 'radius' to outline"):
        a.call("write_guide", {"guide": bad})
    assert a.guides.guide is None


def test_a_choice_named_loosely_is_written_as_the_choice(tmp_path):
    a = assistant(tmp_path)
    a.guides = Shown()
    a.call("write_guide", {"guide": GUIDE.replace("{dbscan.radius_nm: 30}",
                                                  "{algorithm: DBSCAN, dbscan.radius_nm: 30}")})
    assert a.guides.guide.steps[2].values["algorithm"] == "dbscan"


# ------------------------------------------------------------------ the GUI

@pytest.fixture
def controls(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.assistant import launch
    from smappy.gui import assistant_pane
    from smappy.gui.assistant_server import AssistantServer
    from smappy.session import Session
    monkeypatch.setattr(assistant_pane, "preferences", lambda: dict(assistant_pane.DEFAULTS))
    monkeypatch.setattr(launch, "raise_terminal", lambda: False)
    server = AssistantServer(Session(), registry=tmp_path / "gui")
    a = server.assistant
    a.knowledge = tmp_path / "kb"
    a.mode, a.runner = "act", None          # the simulation straight onto the session
    a.call("run_plugin", {"path": "File/Simulate/Simulate",
                          "settings": {"n_frames": 5000}, "apply": True})
    made = assistant_pane.AssistantControls(server.session, server)
    a.mode = "suggest"
    yield made
    for window in made._windows.values():
        window.close()
    if made.guides.window is not None:
        made.guides.window.close()
    server.stop()


def wait_for(condition, seconds=60.0):
    from PySide6.QtWidgets import QApplication
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    return False


def test_do_next_opens_the_step_filled_in_and_its_run_there_is_the_steps(controls):
    a = controls.server.assistant
    a.call("write_guide", {"guide": GUIDE})
    window = controls.guides.window
    assert window.isVisible() and window.steps.count() == 4
    assert window.next_button.text() == "Do next" and "bins = 60" in window.detail.text()
    controls.guides.do_next()
    panel = controls._windows[STATS].panel
    assert panel.form.value().bins == 60
    step = controls.guides.guide.steps[0]
    assert step.status == "opened"
    # the user changes a value, and runs it there
    settings = panel.form.value()
    settings.bins = 70
    panel.form.set(settings)
    panel.run()
    assert wait_for(lambda: step.status == "done")
    assert step.changed() == {"bins": (60, 70)}
    # the condition: the simulation's precision is not below 1 nm
    assert step.outcome.passed is False and "precision_median_nm" in step.outcome.said
    assert step.result and a.call("figure", {"result": step.result})
    # the list moves on, and the troubled step offers the assistant
    assert controls.guides.guide.current() == 1
    window.steps.setCurrentRow(0)
    assert window.ask_button.isVisibleTo(window)
    question = controls.guides.ask(0)
    from PySide6.QtWidgets import QApplication
    assert QApplication.clipboard().text() == question
    assert "step 1 (Look at the precision)" in question and "bins from 60 to 70" in question
    state = a.call("read_guide")
    assert state["steps"][0]["outcome"]["passed"] is False


def test_a_look_is_done_once_shown_and_a_step_may_be_passed_over(controls, tmp_path,
                                                                 monkeypatch):
    from smappy import plugins
    a = controls.server.assistant
    a.call("write_guide", {"guide": GUIDE})
    g = controls.guides
    g.skip()                                         # the first, passed over
    g.do_next()                                      # the look: no GUI to outline, done
    assert [s.status for s in g.guide.steps[:2]] == ["skipped", "done"]
    assert g.guide.current() == 2
    g.do_next(3)                                     # out of order: it says what is missing
    assert "`cluster_id`" in g.message and "step 3" in g.message
    monkeypatch.setattr(plugins, "chains_dir", lambda: tmp_path / "chains")
    written = g.save_chain("my clusters")
    assert written.name == "my-clusters.chain.yaml"
    from smappy.chain import read
    assert [s.plugin for s in read(written).steps] == [CLUSTERS, "Analysis/Measure/Region statistics"]
    with pytest.raises(FileExistsError):
        g.save_chain("my clusters")


def test_in_the_main_window_a_pinned_step_opens_in_its_tab_with_its_fields_outlined(
        tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.assistant import launch
    from smappy.gui.app import ControlWindow, RenderWindow
    from smappy.session import Session
    monkeypatch.setattr(launch, "raise_terminal", lambda: False)
    session = Session()
    render = RenderWindow(session)
    control = ControlWindow(session, render)
    try:
        controls = control._assistant()
        a = controls.server.assistant
        a.knowledge = tmp_path / "kb"
        a.call("write_guide", {"guide": GUIDE})
        g = controls.guides
        g.do_next()
        assert not g.message, g.message                    # outlined without a complaint
        pinned = control._pinned(STATS)
        assert pinned is not None
        index, tab, instance = pinned
        assert control.tabs.currentIndex() == index and tab.open_instance() == instance.id
        assert tab.slots[instance.id].ensure().form.value().bins == 60
        assert g.guide.steps[0].status == "opened"
        g.do_next(1)                                       # the Render tab, brought forward
        assert not g.message, g.message
        assert g.guide.steps[1].status == "done"
        # the guide's window is read like any other
        assert "Guide" in [w["name"] for w in a.call("read_gui")["windows"]]
    finally:
        if control.assistant_controls is not None and controls.guides.window is not None:
            controls.guides.window.close()
        render.close()
        control.close()


# ------------------------------------------- a proposal: a guide's step of one

def test_a_proposal_with_a_failed_check_stays_with_ask_and_goes_once_seen(controls):
    from smappy.gui.assistant_pane import ProposalList
    from smappy.assistant.tools import ToolError
    a = controls.server.assistant
    listed = ProposalList(controls)
    with pytest.raises(ToolError, match="the check"):
        a.call("run_plugin", {"path": STATS, "apply": True, "check": "import os"})
    ident = a.call("run_plugin", {"path": STATS, "apply": True, "settings": {"bins": 60},
                                  "reason": "to see the precision",
                                  "look": "the precision's histogram",
                                  "check": "precision_median_nm < 1"})["proposed"]["id"]
    controls.changed.emit()
    assert "then look at:" in listed.why.text() and "bins = 60" in listed.why.text()
    panel = controls.open_proposal(ident)
    assert panel.form.value().bins == 60
    panel.run()
    assert wait_for(lambda: a.proposal(ident).status == "done")
    proposal = a.call("list_proposals")[0]
    assert proposal["outcome"]["passed"] is False and proposal["check"]
    # it stays, its checks on the card, offering the assistant instead of Open
    assert [p.id for p in controls.live()] == [ident]
    assert "precision_median_nm &lt; 1: no" in listed.why.text()
    assert listed.ask.isVisibleTo(listed) and not listed.go.isVisibleTo(listed)
    question = controls.ask(ident)
    assert ident in question and "precision_median_nm < 1: no" in question
    listed.dismiss.click()
    assert a.proposal(ident).status == "done" and not controls.live()


def test_a_proposal_that_ran_cleanly_leaves_the_list(controls):
    a = controls.server.assistant
    ident = a.call("run_plugin", {"path": STATS, "apply": True,
                                  "check": "precision_median_nm < 100"})["proposed"]["id"]
    panel = controls.open_proposal(ident)
    panel.run()
    assert wait_for(lambda: a.proposal(ident).status == "done")
    assert a.proposal(ident).outcome["passed"] is True and not controls.live()


def test_in_the_main_window_a_proposal_opens_in_its_tab_outlined(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.assistant import launch
    from smappy.gui.app import ControlWindow, RenderWindow
    from smappy.session import Session
    monkeypatch.setattr(launch, "raise_terminal", lambda: False)
    session = Session()
    render = RenderWindow(session)
    control = ControlWindow(session, render)
    try:
        controls = control._assistant()
        a = controls.server.assistant
        a.knowledge = tmp_path / "kb"
        a.mode = "suggest"
        ident = a.call("run_plugin", {"path": STATS, "apply": True,
                                      "settings": {"bins": 60}})["proposed"]["id"]
        panel = controls.open_proposal(ident)
        index, tab, instance = control._pinned(STATS)
        assert panel is tab.slots[instance.id].ensure()       # its tab, not a window
        assert control.tabs.currentIndex() == index and panel.form.value().bins == 60
        assert not controls.message                           # outlined without a complaint
        assert STATS not in (getattr(control, "_plugin_windows", None) or {})
    finally:
        render.close()
        control.close()


# --------------------------------------- open_plugin: shown where the user works

def test_open_plugin_with_a_reason_is_a_suggestion_opened_whose_run_is_the_users(controls):
    from smappy.gui.assistant_pane import ProposalList
    a = controls.server.assistant
    listed = ProposalList(controls)
    answer = a.call("open_plugin", {"path": STATS, "settings": {"bins": 60},
                                    "reason": "the precision answers your question",
                                    "look": "the precision's histogram"})
    ident = answer["proposal"]
    assert answer["where"] == "its own window"       # not pinned here: no main window
    proposal = a.proposal(ident)
    assert proposal.status == "opened" and [p.id for p in controls.live()] == [ident]
    assert "the precision answers your question" in listed.why.text()
    panel = controls._windows[STATS].panel
    assert panel.form.value().bins == 60 and not controls.server.session.can_undo
    panel.run()
    assert wait_for(lambda: proposal.status == "done")
    assert proposal.result and proposal.ran_with["bins"] == 60


def test_a_load_proposal_names_the_file_once_its_path_in_the_tooltip(controls):
    from smappy.gui.assistant_pane import ProposalList, describe
    a = controls.server.assistant
    path = "/a/long/folder/of/results/fig2a_filter0.99prob_color_assignment.h5"
    ident = a._propose("load", {"path": path}, "the last data set")["proposed"]["id"]
    listed = ProposalList(controls)
    proposal = a.proposal(ident)
    assert describe(proposal) == "Open fig2a_filter0.99prob_color_assignment.h5"
    assert listed.text.toolTip() == path
    assert "with:" not in listed.why.text() and "the last data set" in listed.why.text()


def test_in_the_main_window_open_plugin_shows_the_pinned_section_in_its_tab(
        tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.assistant import launch
    from smappy.gui.app import ControlWindow, RenderWindow
    from smappy.session import Session
    monkeypatch.setattr(launch, "raise_terminal", lambda: False)
    session = Session()
    render = RenderWindow(session)
    control = ControlWindow(session, render)
    try:
        controls = control._assistant()
        a = controls.server.assistant
        a.knowledge = tmp_path / "kb"
        a.mode = "suggest"
        control.tabs.setCurrentIndex(0)
        answer = a.call("open_plugin", {"path": STATS, "settings": {"bins": 60}})
        index, tab, instance = control._pinned(STATS)
        assert control.tabs.currentIndex() == index
        assert answer["where"] == f"the {control.tabs.tabText(index)} tab"
        assert tab.slots[instance.id].ensure().form.value().bins == 60
        assert "proposal" not in answer and not a.proposals    # only shown: nothing proposed
        assert STATS not in (getattr(control, "_plugin_windows", None) or {})
        assert not controls.message
    finally:
        render.close()
        control.close()
