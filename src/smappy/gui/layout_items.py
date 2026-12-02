"""Layout items' Python wrappers are forgotten as soon as PySide makes them.

A workaround for a crash in PySide 6.10 and 6.11 that took a test worker or
two in most `--slow -n auto` runs (2026-11 and -12): a segfault reading
address 0 in `PySide::SignalManager::retrieveMetaObject`, under the
constructor of whatever QObject was being made -- `QTimer()` in conftest's
`modal_guard`, a `QWidget`, a `QVBoxLayout`, a `QAction`, a pyqtgraph item --
or under `QMenu::actionEvent`.

The chain.  shiboken keeps a map from C++ addresses to Python wrappers.  A
`QWidgetItem` or `QSpacerItem` -- what a layout holds for each widget and
stretch, made by Qt in C++ -- gets a wrapper in that map when Python sees
it: `layout.itemAt(i)`, or PySide's own glue (``addLayoutOwnership``) in
`addLayout`, `addRow` and `itemAt` itself, which wraps every item of a
sub-layout -- one added already filled to a layout with a parent widget, or
one `itemAt` hands back -- and makes each a child of the outer layout's
wrapper, which so keeps it for as long as it lives.  A layout item is not a QObject: when Qt deletes it -- its widget
deleted, moved to another layout, given another parent -- nothing tells
shiboken, and the wrapper stays in the map under an address that is now
free.  The next C++ object malloc puts there is often a QObject (a QTimer is
made before every test).  Its `metaObject()` asks the map for the wrapper at
its own address, gets the old item's -- in 6.11 the map is a multimap and
the first entry wins -- and PySide reads the QObject data of a type that
has none: NULL.  A window built here left about 530 such wrappers and two
stale ones; a test that rebuilds the tabs, ten.  The Qt forum has the same
crash from table items and layout items (topic 164861, 6.10.2 and 6.11.1).

So the wrappers are taken out of the map right away: `install` wraps the
methods whose glue makes them (not virtual ones -- a Python attribute of
that name on a PySide class is taken by Qt as an override, and every layout
pass would call into Python), and `forget` is for the few places that ask
`itemAt` themselves.  `shiboken6.invalidate` does the forgetting: for an
object C++ made, it marks the wrapper invalid and releases its map entry;
the C++ item is untouched and its layout goes on as before.  A Python layout
(`widgets.FlowLayout`) keeps its own items' wrappers and is left alone.
"""
from __future__ import annotations

import shiboken6
from PySide6.QtWidgets import QBoxLayout, QFormLayout, QGridLayout, QLayout, QLayoutItem

_installed = False


def forget(item) -> None:
    """Take a C++-made layout item's wrapper out of shiboken's map; not the item.

    For a wrapper Python is done with: using it afterwards raises "already
    deleted", while the item lives on in its layout.  A sub-layout (a QObject,
    whose own wrapper hears of its deletion) has its items forgotten instead:
    asking a layout for one -- ``itemAt`` too -- wraps every item in it.
    Nothing Python made itself is touched.
    """
    if item is None or not shiboken6.isValid(item):
        return
    if isinstance(item, QLayout):
        forget_items(item)
    elif isinstance(item, QLayoutItem) and not shiboken6.createdByPython(item):
        shiboken6.invalidate(item)


def widget_at(layout, index: int):
    """The widget of ``layout``'s item ``index`` (None for a stretch, a sub-layout or
    no item), its item's wrapper forgotten: ``layout.itemAt(index).widget()``
    without leaving the item in shiboken's map."""
    item = layout.itemAt(index)
    if item is None:
        return None
    widget = item.widget()
    forget(item)
    return widget


def keeps_its_items(layout) -> bool:
    """Whether ``layout`` is a Python layout (`widgets.FlowLayout`), which holds its
    items' wrappers and hands them to Qt again: never `forget` its items."""
    return not type(layout).__module__.startswith("PySide6")


def forget_items(layout) -> None:
    """`forget` every item of ``layout`` and of its sub-layouts."""
    if layout is None or not shiboken6.isValid(layout) or keeps_its_items(layout):
        return
    for index in range(layout.count()):
        forget(layout.itemAt(index))


def _forgetting(original):
    """``original``, then its layout arguments' items forgotten."""
    def method(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        for value in (*args, *kwargs.values()):
            if isinstance(value, QLayout):
                forget_items(value)
        return result
    method.__name__ = getattr(original, "__name__", "method")
    method.__qualname__ = getattr(original, "__qualname__", method.__name__)
    method.__doc__ = getattr(original, "__doc__", None)
    method.__wrapped__ = original
    return method


#: the non-virtual methods whose glue wraps a sub-layout's items
METHODS = ((QBoxLayout, "addLayout"), (QBoxLayout, "insertLayout"),
           (QGridLayout, "addLayout"),
           (QFormLayout, "addRow"), (QFormLayout, "insertRow"), (QFormLayout, "setLayout"))


def install() -> None:
    """Wrap `METHODS` once, for every layout in the process."""
    global _installed
    if _installed:
        return
    _installed = True
    for cls, name in METHODS:
        setattr(cls, name, _forgetting(cls.__dict__[name]))
