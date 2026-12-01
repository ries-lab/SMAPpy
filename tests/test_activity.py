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
