"""How a settings field is shown: `ParamInfo`, and `param` to attach it.

A module of its own, with no smappy imports, so that the algorithm modules
(`pipeline`, `drift`, `rcc`, `group`, `calibrate`) can declare how their
settings are shown on the fields themselves -- the one way there is -- without
importing the plugin machinery.  `smappy.plugins` re-exports both.
"""
from __future__ import annotations

from dataclasses import MISSING, dataclass, field
from typing import Any, Optional, Sequence

_META = "smappy"


@dataclass
class ParamInfo:
    """How a settings field is presented.  Everything is optional."""
    label: Optional[str] = None
    unit: Optional[str] = None
    help: Optional[str] = None
    min: Optional[float] = None
    max: Optional[float] = None
    choices: Optional[Sequence] = None   # values, or (value, label) pairs; may be a callable
    advanced: bool = False      # hidden behind "more"
    hidden: bool = False        # scripting only
    # "open_file", "save_file", "dir": a path with a browse button.
    # "text": a line that is given the width of the form, for something
    # written rather than dialled -- an expression, a list of names
    kind: Optional[str] = None
    file_filter: str = ""       # a Qt-style name filter for those, "TIFF (*.tif)"
    # for "columns": [] means every name -- an export's columns, which stay
    # all of them for a table that has more -- or, False, none ticked: a
    # list of extras, such as the values in a title
    empty_is_all: bool = True
    # for "columns": the list behind a button naming what is ticked, opened
    # on a click, rather than open in the form -- for a list of extras that
    # most runs leave as it is
    popup: bool = False
    # for "columns": named groups of names, ``(("position", ("x_nm", ...)),
    # ...)``, each shown under a header whose tick ticks its members (the
    # rest under *other*); a shortcut on screen, the value stays the names
    groups: Optional[Sequence] = None
    # for a part: shown folded until it is opened.  A chain's steps are, so a
    # chain of eight plugins reads as eight lines rather than eight forms
    collapsed: bool = False
    # on the row of the field before it, with its label as a small word in
    # between: "photons [5000] +- [2500]" rather than a second row
    beside: bool = False
    # an option of the field named, its own row with the label set in a step
    # (the value stays in its column): *moving window* under *track axis
    # from*, so it reads as that choice's option and not as one of its own
    under: str = ""
    # kind="preset": a name chosen from saved settings, with *save...* and
    # *delete* beside it; and for a list of parts, where saved items are.
    # A callable giving the folders, the user's first (`smappy.presets`)
    store: Optional[Any] = None
    # for a list of parts: the item's field a row of the list is named by,
    # and the item's bool field its tick sets ("" for none)
    item_name: str = "name"
    item_on: str = "on"
    # an optional number without an *auto* box: the value it stands for shown in grey, typing over it
    # makes it the user's, ↺ gives it back (`gui.params._Field.type_over`, the microscope control's way)
    type_over: bool = False
    # a number whose value here means *auto* (a 0 that files already hold): shown with an *auto* box and
    # what it resolves to (`set_hint`) instead of as the number, while the setting stays this value
    auto_value: Optional[float] = None


def param(default: Any = MISSING, *, default_factory: Any = MISSING, **info):
    """A dataclass ``field`` carrying :class:`ParamInfo` for the GUI."""
    metadata = {_META: ParamInfo(**info)}
    if default_factory is not MISSING:
        return field(default_factory=default_factory, metadata=metadata)
    return field(default=default, metadata=metadata)
