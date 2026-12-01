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
