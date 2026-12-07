"""The status bar's indicator of what runs (`gui.activity`)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from smappy.gui.activity import Activity, ActivityIndicator, summary  # noqa: E402


def test_the_summary_names_one_task_and_counts_several():
    assert summary([]) == ""
    assert summary([("COMET drift correction", 75)]) == "COMET drift correction  1:15"
    assert summary([("loading", 3), ("RCC", 70)]) == "2 running  1:10"


def test_the_indicator_shows_only_while_something_runs():
    from smappy.gui import make_app
    make_app()
    source = Activity()
    indicator = ActivityIndicator(source=source)
    indicator.show()
    indicator.refresh()
    assert indicator.isHidden()
    source.begin("a", "Find clusters")
    assert not indicator.isHidden()
    assert indicator.label.text().startswith("Find clusters")
    source.begin("b", "loading")
    assert indicator.label.text().startswith("2 running")
    source.end("a")
    source.end("b")
    source.end("b")                        # ending twice is harmless
    assert indicator.isHidden()


def test_a_preview_is_shown_while_it_runs_and_a_follow_roi_step_is_not():
    """A fitter's Preview takes seconds; a follow-ROI step runs many times a
    second while an ROI is dragged, and a mark flashing on each is noise."""
    import threading
    import time
    from dataclasses import dataclass

    from PySide6.QtWidgets import QApplication

    from smappy.gui import make_app
    from smappy.gui.activity import activity
    from smappy.gui.plugin_panel import PluginPanel
    from smappy.plugins import Plugin, Result
    from smappy.session import Session

    make_app()
    release = threading.Event()

    @dataclass
    class Nothing:
        pass

    class Slow(Plugin):
        changes_locs = False
        Settings = Nothing
        name = "Slow"

        def run(self, ctx, settings):
            release.wait(10)
            return Result()

        def preview(self, ctx, settings):
            release.wait(10)
            return Result()

    def names():
        return [name for name, _ in activity().tasks()]

    def settle(panel):
        deadline = time.monotonic() + 10
        while panel.busy and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)
        QApplication.processEvents()

    panel = PluginPanel(Slow, Session())
    panel._start("preview", "previewing...")
    assert "Slow: preview" in names()
    release.set()
    settle(panel)
    assert "Slow: preview" not in names()

    release.clear()
    panel._start("follow", "measuring...")
    assert not any(n.startswith("Slow") for n in names())
    release.set()
    settle(panel)


def test_a_thread_is_shown_until_it_finishes_however_it_ends():
    from PySide6.QtCore import QThread
    from PySide6.QtWidgets import QApplication

    from smappy.gui import make_app
    from smappy.gui.activity import activity, while_running

    make_app()
    thread = QThread()
    while_running(thread, "PSF calibration")
    assert "PSF calibration" in [n for n, _ in activity().tasks()]
    thread.start()
    thread.quit()
    thread.wait()
    QApplication.processEvents()
    assert "PSF calibration" not in [n for n, _ in activity().tasks()]


def _settle(panel, limit=10):
    import time
    from PySide6.QtWidgets import QApplication
    deadline = time.monotonic() + limit
    while panel.busy and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()


def test_an_outcome_says_how_it_ended_in_few_words():
    from smappy.gui.activity import Outcome
    assert Outcome("Spline 3D", "done", 252).text() == "Spline 3D done (4:12)"
    assert Outcome("Statistics", "done").text() == "Statistics done"
    assert Outcome("RCC", "warnings", count=2).text() == "RCC: 2 warnings"
    assert Outcome("RCC", "warnings", count=1).text() == "RCC: 1 warning"
    assert Outcome("Spline 3D", "failed").text() == "Spline 3D failed"
    long = Outcome("open 2026-12-01_npc_U2OS_cell3_sml.h5", "done")
    assert len(long.text()) < 40 and long.text().endswith(".h5 done")
    assert long.text(full=True) == "open 2026-12-01_npc_U2OS_cell3_sml.h5 done"


def test_the_mark_keeps_the_last_outcome_until_the_next_and_counts_an_unseen_failure():
    from smappy.gui import make_app
    from smappy.gui.activity import KEEP, outcome_summary
    make_app()
    source = Activity()
    indicator = ActivityIndicator(source=source)
    indicator.show()
    opened = []
    source.finish("Spline 3D", "failed", 5, "no camera", open=lambda: opened.append(1))
    assert not indicator.isHidden() and "Spline 3D failed" in indicator.label.text()
    assert "#e0453a" in indicator.label.text()
    source.begin("a", "loading")                   # running: the spinner's words
    assert indicator.label.text().startswith("loading")
    source.end("a")
    assert "Spline 3D failed" in indicator.label.text()   # and back to the outcome
    source.finish("Statistics", "done", 2)
    assert outcome_summary(source) == ("Statistics done (0:02)", "", "+1 failed")
    source.open()                                  # a click opens the unseen failure
    assert opened == [1] and source.earlier_failed() == 0
    assert "+1" not in indicator.label.text()
    for i in range(KEEP + 3):
        source.finish(f"step {i}", "done")
    assert len(source.outcomes) == KEEP
    menu = indicator.results_menu()
    assert menu.actions()[0].text().endswith(f"step {KEEP + 2} done")


def test_a_run_leaves_its_outcome_and_a_preview_leaves_the_last_one_alone():
    """Only a proper action replaces the mark: a warning is not overwritten
    by a Preview or a follow-ROI step."""
    from dataclasses import dataclass

    from smappy.gui import make_app
    from smappy.gui.activity import activity
    from smappy.gui.plugin_panel import PluginPanel
    from smappy.plugins import Plugin, Result
    from smappy.session import Session

    make_app()
    activity().clear()

    @dataclass
    class How:
        fail: bool = False
        warn: bool = False

    class Probe(Plugin):
        changes_locs = False
        Settings = How
        name = "Probe"

        def run(self, ctx, settings):
            if settings.fail:
                raise ValueError("no camera for this file")
            if settings.warn:
                ctx.warn("one thing")
                ctx.warn("another")
            return Result(text="42 found")

        def preview(self, ctx, settings):
            return Result()

    panel = PluginPanel(Probe, Session())
    panel.form.set_values({"warn": True})
    panel._start("run", "running...", ask=False)
    _settle(panel)
    last = activity().last()
    assert (last.name, last.state, last.count) == ("Probe", "warnings", 2)
    assert "another" in last.detail
    panel._start("preview", "previewing...")
    _settle(panel)
    assert activity().last() is last                     # a Preview: no outcome
    panel.form.set_values({"warn": False})
    panel._start("run", "running...", ask=False)
    _settle(panel)
    assert activity().last().state == "done" and activity().last().detail == "42 found"
    panel.form.set_values({"fail": True})
    panel._start("run", "running...", ask=False)
    _settle(panel)
    last = activity().last()
    assert last.state == "failed" and "no camera" in last.detail
    shown = []
    panel.show_details = lambda: shown.append(1)
    activity().open(last)                                # brings the panel, its details
    assert shown == [1]
    activity().clear()


def test_an_error_nobody_caught_is_said_in_red():
    import sys

    from smappy.gui import make_app
    from smappy.gui.activity import activity, install_excepthook
    make_app()
    activity().clear()
    before = sys.excepthook
    install_excepthook()
    try:
        def broken_slot():
            raise RuntimeError("the menu's code failed")
        try:
            broken_slot()
        except RuntimeError:
            sys.excepthook(*sys.exc_info())
    finally:
        sys.excepthook = before
    last = activity().last()
    assert last.state == "failed" and last.name == "error in broken_slot"
    assert "menu's code" in last.detail
    activity().clear()


def test_the_message_is_cut_with_dots_and_whole_on_hover_and_kept():
    from smappy.gui import make_app
    from smappy.gui.status_bar import MessageBar
    make_app()
    bar = MessageBar()
    bar.resize(200, 22)
    bar.show()
    long = "saved /Users/somebody/data/2026-12-01_npc_U2OS_cell3_sml.h5"
    bar.showMessage(long)
    bar.message.resize(150, 20)
    assert bar.currentMessage() == long                   # Qt still holds it whole
    shown = bar.message.text()
    assert shown != long and shown.endswith("…")
    assert bar.message.toolTip().startswith(long)
    bar.showMessage("second")
    assert [t for _, t in bar.message.history] == [long, "second"]
    menu = bar.message.history_menu()
    assert menu.actions()[0].toolTip() == "second"        # newest first


def test_limit_resources_is_a_gauge_while_off_and_says_limited_while_on(monkeypatch):
    from smappy import resources
    from smappy.gui import make_app
    from smappy.gui.share_switch import ShareChip
    make_app()
    state = {"on": False}
    monkeypatch.setattr(resources, "shared", lambda: state["on"])
    monkeypatch.setattr("smappy.gui.share_switch.resources.set_shared",
                        lambda on: state.update(on=on))
    chip = ShareChip()
    assert chip.text() == "" and chip.sizeHint().width() < 40
    chip.click()
    assert state["on"] and chip.text() == "limited" and chip.isChecked()
    chip.click()
    assert not state["on"] and chip.text() == ""
