"""Layout items leave no wrapper in shiboken's map (`smappy.gui.layout_items`).

A wrapper left there after Qt deleted its item made the next QObject at that
address crash in `retrieveMetaObject`: a worker or two of most `--slow -n auto`
runs in 2026-11 and -12.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication

    import smappy.gui  # noqa: F401  -- installs the workaround, as every GUI entry does
    return QApplication.instance() or QApplication([])


def mapped_items():
    """The wrappers of layout items Qt made (not sub-layouts, not Python's own items)."""
    import shiboken6
    from PySide6.QtWidgets import QLayout, QLayoutItem

    from smappy.gui.widgets import FlowLayout
    wrappers = shiboken6.getAllValidWrappers()
    kept = {id(item) for o in wrappers if isinstance(o, FlowLayout) for item in o._items}
    return [o for o in wrappers if isinstance(o, QLayoutItem) and not isinstance(o, QLayout)
            and not shiboken6.createdByPython(o) and id(o) not in kept]


def test_a_sub_layout_added_filled_leaves_none_of_its_items_in_the_map(app):
    from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget
    before = len(mapped_items())
    keep = []
    for _ in range(20):
        w = QWidget()
        outer = QVBoxLayout(w)
        header = QHBoxLayout()
        button = QPushButton("x")
        header.addWidget(button)
        header.addWidget(QLabel("title"))
        header.addStretch(1)
        outer.addLayout(header)           # PySide's glue wraps every item of header
        button.setParent(None)            # Qt deletes the button's item
        keep.append((w, button))
    assert len(mapped_items()) == before
    # and the layout goes on as before
    w, _ = keep[0]
    assert w.layout().itemAt(0).layout().count() == 2


def test_asking_a_layout_for_a_sub_layout_leaves_its_items_out_of_the_map(app):
    from PySide6.QtWidgets import QFormLayout, QLabel, QLineEdit, QVBoxLayout, QWidget

    from smappy.gui.layout_items import widget_at
    w = QWidget()
    outer = QVBoxLayout(w)
    form = QFormLayout()
    outer.addLayout(form)
    for k in range(5):
        form.addRow(QLabel(f"row {k}"), QLineEdit())
    outer.addWidget(QLabel("below"))
    before = len(mapped_items())
    # itemAt of a sub-layout wraps all its items; widget_at forgets them again
    assert widget_at(outer, 0) is None
    assert isinstance(widget_at(outer, 1), QLabel)
    assert len(mapped_items()) == before


def test_the_main_windows_leave_no_layout_item_in_the_map(app, tmp_path, monkeypatch):
    monkeypatch.setenv("SMAPPY_CONFIG_DIR", str(tmp_path / "config"))
    from smappy import config
    config.load(reload=True)
    from smappy.gui.app import ControlWindow, RenderWindow
    from smappy.session import Session
    before = len(mapped_items())
    session = Session()
    window = ControlWindow(session, RenderWindow(session))
    left = mapped_items()[before:]
    assert not left, f"{len(left)} layout items in shiboken's map, e.g. the widgets " \
        f"{[type(o.widget()).__name__ for o in left[:8]]}: a Python itemAt or a filled " \
        "sub-layout added; see smappy.gui.layout_items"
    window.close()


CRASH = """
import os, sys
sys.path.insert(0, {src!r})
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import smappy.gui
from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QApplication, QHBoxLayout, QPushButton, QVBoxLayout, QWidget
app = QApplication([])
keep = []
for _ in range(500):
    w = QWidget()
    outer = QVBoxLayout(w)
    header = QHBoxLayout()
    button = QPushButton("x")
    header.addWidget(button)
    outer.addLayout(header)
    button.setParent(None)
    keep.append(w)
objects = [QObject() for _ in range(20000)] + [QTimer() for _ in range(20000)]
print("survived", flush=True)
os._exit(0)
"""


def test_new_qobjects_do_not_crash_where_deleted_layout_items_were():
    """Without the workaround this crashed every time, after fewer than 50 items:
    `Sbk_QWidget_Init` -> `retrieveMetaObject` reading address 0."""
    run = subprocess.run([sys.executable, "-c", textwrap.dedent(CRASH.format(src=str(SRC)))],
                         check=False, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and "survived" in run.stdout, run.stderr[-2000:]
