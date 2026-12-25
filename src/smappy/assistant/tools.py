"""The assistant's tools: plain functions over a `Session`, answering in JSON.

Every tool is a method of `Assistant` marked with `tool`, which records its
description and its arguments' JSON schema -- what an MCP client is shown --
so the protocol layer only lists them and calls them.  Nothing here imports
Qt or the protocol: a test, a script and the GUI's server
(`gui/assistant_server.py`) call the same methods.

**Reading, trying, changing.**  Most tools only read.  `run_plugin` with
``apply=false`` *tries*: it runs on a copy of the session (`Session.scratch`,
which shares the arrays and copies nothing) and hands back what the plugin
said, its numbers and its figures, while the user's session stays as it was.
A *change* -- a run applied, a file loaded, a filter set, an undo -- is made
only in *act* mode; in *suggest* mode it is recorded as a proposal, which the
GUI offers the user to run.  The assistant cannot switch the mode: the
user sets it, here with ``--mode`` and in the GUI with its pane's switch.

**View changes in the running GUI.**  With the GUI attached (a ``viewer``),
the changes to what is shown rather than to the data -- a filter, grouping,
a layer's display (`set_layer`), the 2D view moved by `show` -- are made
in *suggest* mode too: the user sees
them at once, and a proposal to look somewhere would be a click to make a
click.  Headless there is nobody looking, and they stay proposals.

**Files are written where the user asks, and never over one in silence.**  A
setting that names a file to write (``kind="save_file"``) may name any place
the user can write, but only a file of the kinds SMAPpy writes and never in a
hidden or a system folder (`_allowed`); a relative path is under the output
folder.  A file already there is overwritten only on the user's word in
SMAPpy's own dialog (`ask_overwrite`, never the model's ``confirm``); without
a window to ask in it is kept and the run writes under the next free name
(`_settle_writes`, `smappy.overwrite`).  Files the session reads or has open
are never written over.  This holds in either mode and on a copy too, since a
plugin run on a copy still writes its file; an export (``File/Export/...``)
must name its file.  Until 2026-12 a file had to be under the output folder or
new beside the data: a user's chosen folder was refused, and the script the
assistant wrote around it overwrote the user's pictures.
"""
from __future__ import annotations

import base64
import dataclasses
import inspect
import io
import itertools
import json
import re
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from ..images import load_images
from ..lut import get as lut_table, groups as lut_groups
from ..render import MODES as RENDER_MODES
from . import index, knowledge

MODES = ("suggest", "act")
# a figure is drawn at this size and resolution: legible to a model, a few
# tens of kilobytes rather than the hundreds a print-quality PNG takes
FIGURE_DPI = 90
MAX_SOURCE = 60_000          # characters of source in one answer
MAX_VALUES = 5000           # values read_values hands back at most
MAX_RESULTS = 50             # results kept for `figure`; the oldest go
# ... and no more than this held by them in all, the newest always kept: a
# PSF calibration's result holds its bead stacks, aligned beads and model,
# gigabytes each, and fifty of them took a GUI to 71 GB (issue #172)
MAX_RESULT_BYTES = 2 * 1024 ** 3


@dataclass
class Image:
    """A PNG to show the model, not to describe in JSON."""
    png: bytes
    caption: str = ""

    def base64(self) -> str:
        return base64.b64encode(self.png).decode("ascii")


@dataclass
class ToolSpec:
    name: str
    description: str
    params: Dict[str, Dict[str, Any]]      # JSON schema of each argument
    required: List[str]
    function: Callable

    def schema(self) -> Dict[str, Any]:
        return {"type": "object", "properties": self.params,
                "required": self.required, "additionalProperties": False}


def tool(description: str, needs: str = "", **params: Dict[str, Any]):
    """Mark a method as a tool.  Each keyword is an argument's JSON schema;
    one with a ``default`` in the method's signature is optional.
    ``needs="viewer"`` (or ``"panels"``, ``"windows"``) lists the tool only
    where the assistant has that -- the running GUI's view, its plugin
    windows, its other windows: a
    model shown a tool that always refuses would keep trying it."""
    def mark(function):
        function._tool = (description, params)
        function._needs = needs
        return function
    return mark


# said in place of a count while the GUI merges a large table's blinks
MERGING = ("the blinks are being merged, a few seconds for a large table; the "
           "layer shows nothing until then: ask again")


class Later:
    """An answer that comes later: a run the GUI makes through the plugin's
    own panel, on its thread, ends after the call has returned
    (`Assistant.runner`).  ``then(callback)`` is told ``(value, None)`` or
    ``(None, why)`` once, whenever that is -- at once if it has been."""

    def __init__(self):
        self._outcome: Optional[tuple] = None
        self._callbacks: List[Callable] = []

    def then(self, callback: Callable) -> None:
        if self._outcome is not None:
            callback(*self._outcome)
        else:
            self._callbacks.append(callback)

    def resolve(self, value) -> None:
        self._end((value, None))

    def fail(self, why: str) -> None:
        self._end((None, why))

    def _end(self, outcome: tuple) -> None:
        if self._outcome is not None:
            return                      # once: a run ends one way
        self._outcome = outcome
        callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            callback(*outcome)


class ToolError(Exception):
    """A call that cannot be done, with what to do instead.  The client gets
    the message as the tool's answer, marked as an error, and not a
    traceback: the model should read *why* and correct the call."""


@dataclass
class Action:
    """One thing the GUI does at a click -- a menu item, a button -- offered
    to the assistant by name (`Assistant.do_action`).

    ``run(**arguments)`` does it, without a dialog: what the click would ask
    for (a file, a layer) is an argument here, described in ``arguments``
    as a JSON schema property each.  ``shows`` marks one that changes only
    what is shown and where -- a window, a tab, a layer selected -- which is
    made in suggest mode too, as `set_filter` is; anything else is a
    proposal there.  The GUI makes them (`gui/assistant_actions.py`); here
    is only what a model is told and how a call is checked.
    """
    name: str                                  # "File/Open", "Render/Add image layer"
    description: str
    run: Callable[..., Any]
    arguments: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    required: Sequence[str] = ()
    shows: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "does": self.description,
                "arguments": self.arguments, "required": list(self.required),
                "changes": "only what is shown" if self.shows else "the session"}


@dataclass
class Proposal:
    id: str
    tool: str
    arguments: Dict[str, Any]
    reason: str
    time: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    # what the user did with it: "proposed", "opened" (its panel, filled in),
    # "done" or "dismissed" -- so the model can ask what became of it
    status: str = "proposed"
    # a run the user made from the panel it opened: its kept result (for
    # `figure`) and the settings it ran with, which the user may have changed
    result: str = ""
    ran_with: Optional[Dict[str, Any]] = None
    # a proposal is a guide's step of one (`smappy.guide`): what to look at
    # afterwards, a condition on the result's numbers, the fields its Open
    # outlines (empty: the settings given), and what the run's checks said
    look: str = ""
    check: str = ""
    fields: List[str] = field(default_factory=list)
    outcome: Optional[Dict[str, Any]] = None
    # the user has seen a done proposal's checks: off the list
    seen: bool = False

    def as_dict(self) -> Dict[str, Any]:
        # the guide step's keys only where given: most proposals have none
        return {k: v for k, v in dataclasses.asdict(self).items()
                if k not in ("look", "check", "fields", "outcome", "seen") or v}

    def step(self):
        """The proposal as a guide's step (`guide.GuideStep`), for the card and
        its Open: a plugin's run as a plugin step, anything else as an action."""
        from ..guide import GuideStep, Outcome
        a = self.arguments
        outcome = Outcome.from_dict(self.outcome) if self.outcome else None
        if self.tool == "run_plugin":
            return GuideStep(title=str(a.get("path", "")).rsplit("/", 1)[-1],
                             plugin=str(a.get("path", "")),
                             values=dict(a.get("settings") or {}), fields=list(self.fields),
                             why=self.reason, look=self.look, check=self.check,
                             status="done" if self.status == "done" else "todo",
                             ran_with=self.ran_with, outcome=outcome)
        # the arguments are the card's heading already (`assistant_pane.describe`):
        # repeated under it, a file's path was cut off twice
        return GuideStep(title=self.tool, action=self.tool, why=self.reason,
                         look=self.look, check=self.check, outcome=outcome)


@dataclass
class Kept:
    """A run's result, kept so its figures can be asked for afterwards;
    ``nbytes`` the arrays it holds that the session does not (`held_bytes`)."""
    id: str
    path: str
    applied: bool
    result: Any
    nbytes: int = 0


# what the walk in `held_bytes` never enters: what it reaches through them is
# not the result's (a module's globals, a class, the Qt side)
_LEAVES = (str, bytes, bytearray, int, float, complex, bool, type(None), type,
           type(np), memoryview, range)


def held_bytes(obj, shared=frozenset(), limit: int = 200_000) -> int:
    """The bytes of the arrays ``obj`` keeps alive -- numpy's, torch's,
    pandas' -- found by walking its attributes, containers and closures,
    each array's memory counted once however many views share it.

    An estimate meant to bound what kept results cost, not an accounting:
    a function's globals, modules, classes, sessions and Qt objects are not
    entered (they are not the result's), and the walk stops after ``limit``
    objects.  ``shared`` holds the ids of arrays to leave out -- the
    session's own table, which a result applied to it holds too, and which
    letting the result go would not free (`Assistant._shared_arrays`)."""
    from ..session import Session
    seen = set()
    counted = set(shared)
    total = 0
    stack = [obj]
    while stack and len(seen) < limit:
        o = stack.pop()
        if id(o) in seen or isinstance(o, _LEAVES):
            continue
        seen.add(id(o))
        if isinstance(o, np.ndarray):
            root = o
            while isinstance(root.base, np.ndarray):
                root = root.base
            if id(root) not in counted:
                counted.add(id(root))
                total += root.nbytes
            continue
        module = type(o).__module__ or ""
        if module.startswith(("PySide", "shiboken")) or isinstance(o, Session):
            continue
        if module.startswith("torch") and hasattr(o, "untyped_storage"):
            try:
                storage = o.untyped_storage()
                key = ("torch", storage.data_ptr())
                if key not in counted:
                    counted.add(key)
                    total += storage.nbytes()
            except Exception:                  # a meta or sparse tensor
                pass
            continue
        if module.startswith("pandas") and hasattr(o, "memory_usage"):
            try:
                total += int(np.sum(o.memory_usage(index=True)))
            except Exception:
                pass
            continue
        if isinstance(o, dict):
            stack.extend(o.keys())
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack.extend(o)
        elif inspect.isfunction(o):            # its closure, never its globals
            stack.extend(c.cell_contents for c in (o.__closure__ or ())
                         if _filled(c))
            stack.extend(o.__defaults__ or ())
            stack.extend((o.__kwdefaults__ or {}).values())
        elif inspect.ismethod(o):
            stack.extend((o.__func__, o.__self__))
        else:
            if callable(getattr(o, "func", None)):     # a partial
                stack.extend((o.func, getattr(o, "args", ()),
                              getattr(o, "keywords", None) or {}))
            stack.extend(_attributes(o))
    return total


def _filled(cell) -> bool:
    try:
        cell.cell_contents
    except ValueError:                         # a cell not yet assigned
        return False
    return True


def _attributes(o) -> list:
    out = list(getattr(o, "__dict__", {}).values()) if hasattr(o, "__dict__") else []
    for klass in type(o).__mro__:
        for name in getattr(klass, "__slots__", ()) or ():
            if isinstance(name, str) and name not in ("__dict__", "__weakref__"):
                value = getattr(o, name, None)
                if value is not None:
                    out.append(value)
    return out


def _plain(value):
    from ..batch import json_safe
    return json_safe(value)


def _replaced(settings, values: Dict[str, Any], what: str):
    """``settings`` (a dataclass) with ``values`` -- dotted names into its
    parts -- put in; a `ToolError` naming the fields for one it lacks."""
    changes: Dict[str, Any] = {}
    nested: Dict[str, Dict[str, Any]] = {}
    names = {f.name: f for f in dataclasses.fields(settings)}
    for key, value in values.items():
        head, _, rest = str(key).partition(".")
        if head not in names:
            raise ToolError(f"{what} has no {head!r}; it has {', '.join(names)}")
        current = getattr(settings, head)
        if rest:
            if not dataclasses.is_dataclass(current):
                raise ToolError(f"{what}.{head} has no parts")
            nested.setdefault(head, {})[rest] = value
        elif dataclasses.is_dataclass(current) and isinstance(value, dict):
            nested.setdefault(head, {}).update(value)
        else:
            if isinstance(value, list):
                value = tuple(value)
            elif isinstance(current, bool) and not isinstance(value, bool):
                raise ToolError(f"{what}.{head} is true or false")
            elif (isinstance(current, (int, float)) and not isinstance(current, bool)
                  and value is not None):
                try:
                    value = type(current)(value)
                except (TypeError, ValueError):
                    raise ToolError(f"{what}.{head} is a number") from None
            changes[head] = value
    for head, inner in nested.items():
        changes[head] = _replaced(getattr(settings, head), inner, f"{what}.{head}")
    return dataclasses.replace(settings, **changes)


def _inverted(layer) -> Dict[str, Any]:
    """``{"inverted": [...]}`` for a layer with inverted bounds, else nothing:
    a filter listed without it would read as keeping what it throws away."""
    turned = getattr(layer, "inverted", ())
    return {"inverted": sorted(turned)} if turned else {}


def _pick(name: str, value: str, options: Sequence) -> str:
    """The entry of ``options`` -- ``(value, label)`` pairs -- that ``value``
    means (`Assistant._named`)."""
    low = value.strip().lower()
    for exact, label in options:
        if value == exact:
            return exact
    for exact, label in options:
        if low in (exact.lower(), label.lower()):
            return exact
    found = {exact for exact, label in options
             if low in exact.lower() or low in label.lower()}
    if len(found) == 1:
        return found.pop()
    listed = ", ".join(repr(exact) if exact == label else f"{exact!r} ({label})"
                       for exact, label in options)
    raise ToolError(f"{name}: no {value!r}" + (" that is one entry" if found else "")
                    + f"; it is one of {listed}")


def source_folder() -> Path:
    """The installed package's folder -- a checkout's ``src/smappy``, or
    ``site-packages/smappy`` after pip or uv: the Python code that runs, with
    the plugins' pages beside it.  The C++ is there compiled only."""
    from .. import __file__ as package
    return Path(package).resolve().parent


def _version() -> str:
    from .. import __version__
    return str(__version__)


def source_note() -> str:
    """What a client is told about the code, after `INSTRUCTIONS`: where it
    is.  A coding agent was not told, and grepping it is what it is best at."""
    return (f"\nSMAPpy {_version()}'s own code -- the version that runs -- is in "
            f"{source_folder()}.  read_source shows a module or a plugin; an agent "
            "with file access may also read and grep that folder.  The C++ "
            "(fitting, rendering, neighbour search) is installed compiled only: "
            f"its source is on GitHub, ries-lab/SMAPpy at tag v{_version()}.\n")


def _plugin_paths() -> List[str]:
    from .. import plugins
    return list(plugins.refs())


SKETCH_FIELDS = 12  # the settings find_plugins gives each plugin it finds


def _sketch(path: str) -> Optional[Dict[str, Any]]:
    """A plugin's main settings and their defaults -- the ones not under
    *more* -- so that what `find_plugins` finds can be tried at once.
    It was four calls from a question to a first run (find_plugins,
    read_doc, describe_plugin, run_plugin), and an agent with Python at hand
    found ten lines of numpy cheaper than that and wrote its own analysis
    instead.  Every plugin found gets them, not the best few: the ranking
    is word overlap, and the method the user needs is often third or
    fourth -- one that is cheaper to try than the others is the one tried.
    None where the plugin cannot be imported: the search must still
    answer."""
    from .. import plugins
    from ..batch import _flat_specs
    try:
        fields = _flat_specs(plugins.get(path).specs())
    except Exception:
        return None
    main = {name: _plain(spec.default) for name, spec in fields.items()
            if not spec.info.advanced}
    out: Dict[str, Any] = dict(list(main.items())[:SKETCH_FIELDS])
    more = len(fields) - len(out)
    if more:
        out["..."] = f"{more} more: describe_plugin"
    return out


#: a page longer than this comes back as its outline: its first section and a list of the rest.
#: The Render tab's page (75,000 characters) went whole into one answer, the client spilled it to a
#: file and the model grepped that file for one paragraph (a usage log, 2026-11)
LONG_PAGE = 12_000

_HEADING = re.compile(r"^(#{2,4})\s+(.+?)\s*$", flags=re.M)


def page_outline(body: str) -> str:
    """A long page as its opening and the headings below it, each with its size, so that one
    section is asked for (`page_section`) rather than the whole read."""
    found = list(_HEADING.finditer(body))
    if not found:
        return body[:LONG_PAGE]
    # the opening: everything up to the second top-level heading -- for a plugin's page *What it does*
    tops = [m for m in found if len(m.group(1)) == 2]
    cut = tops[1].start() if len(tops) > 1 else found[min(1, len(found) - 1)].start()
    opening = body[:cut].rstrip()
    if len(opening) > LONG_PAGE:
        opening = opening[:LONG_PAGE] + " [...]"
    lines = [opening, "", f"The page is long ({len(body):,} characters).  Its sections -- "
             "read one with read_doc(path, section=...):"]
    for k, m in enumerate(found):
        if m.start() < cut:
            continue
        end = found[k + 1].start() if k + 1 < len(found) else len(body)
        indent = "  " * (len(m.group(1)) - 2)
        lines.append(f"{indent}- {m.group(2)} ({end - m.start():,} characters)")
    return "\n".join(lines)


def page_section(body: str, name: str) -> str:
    """The section of ``body`` whose heading is ``name`` (case aside; else the first heading that
    contains it), with its subsections, up to the next heading of its level or above."""
    found = list(_HEADING.finditer(body))
    wanted = name.strip().lstrip("#").strip().lower()
    match = next((k for k, m in enumerate(found) if m.group(2).lower() == wanted), None)
    if match is None:
        match = next((k for k, m in enumerate(found) if wanted in m.group(2).lower()), None)
    if match is None:
        # no heading says it: the innermost section whose text does ("copy settings" is a sentence of
        # the Render tab's *Controls*, under no heading of its own)
        at = body.lower().find(wanted)
        before = [k for k, m in enumerate(found) if m.start() <= at] if at >= 0 else []
        if not before:
            raise ToolError(f"no section {name!r}, and no section mentions it; there are "
                            + ", ".join(repr(m.group(2)) for m in found))
        match = before[-1]
    level = len(found[match].group(1))
    end = next((m.start() for m in found[match + 1:] if len(m.group(1)) <= level), len(body))
    return body[found[match].start():end].rstrip()


#: the kinds of ROI the 2D view draws, and `set_roi` with it (`Region`)
ROI_KINDS = ("rect", "circle", "ellipse", "polygon", "line")

#: what the assistant may have SMAPpy write: data, pictures, tables, movies -- never a script or a
#: setting that something runs later
WRITABLE_SUFFIXES = frozenset((
    ".h5", ".hdf5", ".mat", ".csv", ".tsv", ".txt", ".json", ".yaml", ".yml", ".npz", ".npy",
    ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".pdf", ".svg", ".eps", ".gif", ".mp4", ".zip",
    ".safetensors"))

#: folders nothing is written in for the assistant: the system's, the programs', the user's settings
_SYSTEM = ("/System", "/Library", "/usr", "/bin", "/sbin", "/etc", "/private/etc", "/var",
           "/Applications", "/opt/homebrew", "C:/Windows", "C:/Program Files", "C:/Program Files (x86)")


def _forbidden_place(path: Path) -> Optional[str]:
    """Why ``path``'s folder is no place for a file the assistant asked for, or None."""
    resolved = path.expanduser().resolve()
    text = resolved.as_posix()
    for root in _SYSTEM:
        if text == root or text.startswith(root.rstrip("/") + "/"):
            return f"{path}: not in a system folder ({root})"
    home = Path.home().resolve()
    inside = resolved.relative_to(home).parts if _within(resolved, home) else resolved.parts
    for part in inside[:-1]:
        if part.startswith(".") or part in ("Library", "AppData"):
            return f"{path}: not in a hidden or settings folder ({part})"
    if resolved.name.startswith("."):
        return f"{path}: not a hidden file"
    return None


def _within(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


class Assistant:
    """The tools, over one session.

    ``output`` is the folder files may be written to; ``knowledge`` the
    folder of remembered notes.  ``viewer`` is the running GUI's 2D view, or
    None headless: anything with ``frame(xrange, yrange)``, ``reset()`` and
    ``current()`` -> ``((x0, x1), (y0, y1), pixel_nm)``.  ``panels`` shows a
    plugin's panel in the GUI filled in, ``panels(path, settings, fields,
    proposal)`` -> where; None headless.  ``windows`` the GUI's own windows that are not plugins, a
    mapping of name to ``open(roi_id=None)``; None headless.  ``runner``
    makes an applied run in the GUI through the plugin's own panel --
    shown, filled in, its Run pressed -- ``runner(path, cls, settings)`` ->
    a `Later` of the result, or None where it cannot; None headless.
    ``actions`` what the GUI's menus and buttons do, ``actions()`` -> a
    mapping of name to `Action`, asked at each call so that it follows the
    window; None headless.  ``window`` which SMAPpy window this is,
    ``window()`` -> a dict for session_state: an assistant moves between
    windows (`attach`); None headless.  ``gui`` reads and sets what the
    windows show (`gui.gui_read.GuiAccess`: ``overview()``, ``read(name,
    fields)``, ``write(name, values)``, ``focus(name, field)``, ``find(name)``,
    ``changes(entry)``, ``plugin_class(name)``); None headless.
    """

    def __init__(self, session=None, mode: str = "act", output=None,
                 knowledge_folder=None, viewer=None, panels=None,
                 missing_tools=None, windows=None, actions=None, own_code=None):
        if mode not in MODES:
            raise ValueError(f"mode is one of {', '.join(MODES)}, not {mode!r}")
        if session is None:
            from ..session import Session
            session = Session()
        self.session = session
        self.mode = mode
        self.output = Path(output or Path.cwd()).expanduser()
        # the folder the assistant works in (`assistant_pane.working_folder`), or a
        # function giving it, read at each call; None headless.  A trial on a
        # copy that writes only there is a trial in suggest mode too
        # (`_trial_writes`)
        self.own_folder: Optional[Union[Path, Callable[[], Path]]] = None
        # the files this assistant had written, which it writes again without
        # asking (`_settle_writes`): resolved paths
        self._wrote: set = set()
        self.knowledge = Path(knowledge_folder or knowledge.default_folder()).expanduser()
        self.viewer = viewer
        self.panels = panels
        self.windows = windows
        self.actions = actions
        self.runner = None
        self.window = None
        self.gui = None
        # the guide the GUI shows (`gui.guide_panel.GuideControls`: ``show(guide)``,
        # ``current()``); None headless, where a guide has nobody to walk through it
        self.guides = None
        self._gui_results: Dict[int, str] = {}     # a panel's last run, kept once: id -> r<n>
        self.missing_tools = Path(missing_tools or knowledge.missing_tools_file()).expanduser()
        self.own_code = Path(own_code or knowledge.own_code_file()).expanduser()
        # asks the user, in SMAPpy's own window, about files a run would replace:
        # given the paths, "overwrite", "keep" or "cancel" (the GUI's server sets it);
        # None, with no window to ask in: kept, the run writing under a free name
        self.ask_overwrite: Optional[Callable[[List[Path]], Optional[str]]] = None
        # the GUI merges a large table's blinks in a worker (`gui.merging`):
        # ``after_merge(then, failed)`` calls one of them when that has ended
        # (the GUI's server sets it); None headless, where blinks are merged
        # when they are first read
        self.after_merge: Optional[Callable[[Callable, Callable], Any]] = None
        self.proposals: List[Proposal] = []
        self.results: List[Kept] = []
        self._let_go: Dict[str, str] = {}     # id -> why, for `figure`
        self._ids = itertools.count(1)

    # ------------------------------------------------------------- the registry
    @classmethod
    def specs(cls) -> Dict[str, ToolSpec]:
        out: Dict[str, ToolSpec] = {}
        for name, function in inspect.getmembers(cls, inspect.isfunction):
            marked = getattr(function, "_tool", None)
            if marked is None:
                continue
            description, params = marked
            signature = inspect.signature(function)
            required = [p for p in params
                        if signature.parameters[p].default is inspect.Parameter.empty]
            out[name] = ToolSpec(name, description, params, required, function)
        return out

    def tools(self) -> Dict[str, ToolSpec]:
        """The tools this assistant offers: `specs` less those that need
        what it does not have."""
        return {name: spec for name, spec in self.specs().items()
                if not spec.function._needs
                or getattr(self, spec.function._needs, None) is not None}

    def call(self, name: str, arguments: Optional[Dict[str, Any]] = None):
        """Call a tool by name; a `ToolError` for a call that cannot be made."""
        tools = self.tools()
        spec = tools.get(name)
        if spec is None:
            raise ToolError(f"no tool {name!r}; there are {', '.join(sorted(tools))}")
        arguments = dict(arguments or {})
        unknown = sorted(set(arguments) - set(spec.params))
        if unknown:
            raise ToolError(f"{name} has no argument {', '.join(unknown)}; "
                            f"it takes {', '.join(spec.params) or 'none'}")
        missing = [p for p in spec.required if p not in arguments]
        if missing:
            raise ToolError(f"{name} needs {', '.join(missing)}")
        return spec.function(self, **arguments)

    # ------------------------------------------------------------------ helpers
    def _propose(self, tool_name: str, arguments: Dict[str, Any], reason: str,
                 **step: Any) -> Dict:
        """``step``: a guide step's ``look``, ``check`` and ``fields``."""
        proposal = Proposal(f"p{next(self._ids)}", tool_name, arguments, reason,
                            **{k: v for k, v in step.items() if v})
        self.proposals.append(proposal)
        return {"proposed": proposal.as_dict(),
                "note": "suggest mode: nothing was changed.  The user decides; "
                        "say what you propose and why."}

    def _checkable(self, check: str) -> None:
        """A proposal's condition, refused now if it cannot be read."""
        if check:
            from ..guide import GuideError, names_in
            try:
                names_in(check)
            except GuideError as error:
                raise ToolError(str(error)) from None

    def _changing(self) -> bool:
        return self.mode == "act"

    def _viewing(self) -> bool:
        """Whether a change to what is shown is made: in act mode, and in
        suggest mode with the GUI attached (the module's docstring)."""
        return self._changing() or self.viewer is not None

    def proposal(self, ident: str) -> Proposal:
        found = next((p for p in self.proposals if p.id == ident), None)
        if found is None:
            raise ToolError(f"no proposal {ident!r}")
        return found

    def settings_for(self, path: str, values: Optional[Dict[str, Any]] = None):
        """A plugin's settings from a call's flat values, files to write
        under the output folder as `run_plugin` makes them: what the GUI
        fills a proposal's panel with."""
        cls = self._plugin(path)
        return self._settings(cls, self._in_output(cls, values))

    def ran(self, ident: str, result, path: str = "", warnings=(), notice: str = "") -> str:
        """The user ran a proposal from its panel: it is done, its result is
        kept as any run's is, and its checks -- the condition, the plugin's
        ``warnings`` and ``notice`` -- judged as a guide step's.  Returns the
        result's id."""
        from ..guide import outcome_of
        from ..plugins import settings_values
        proposal = self.proposal(ident)
        kept = self._keep(path or proposal.arguments.get("path") or "chain", True, result)
        proposal.status, proposal.result = "done", kept.id
        try:
            proposal.outcome = outcome_of(proposal.step(), result, warnings,
                                          notice).to_dict() or None
        except Exception:               # a check is a help; the run stands without it
            proposal.outcome = None
        if getattr(result, "settings", None) is not None:
            try:
                proposal.ran_with = _plain(settings_values(result.settings))
            except Exception:           # a chain's settings are not flat values
                proposal.ran_with = None
        return kept.id

    def keep_run(self, path: str, result) -> str:
        """A run the user made from a guide's step, kept as any run's result is,
        so `figure` can show it.  Returns its id."""
        return self._keep(path or "guide", True, result).id

    def carry_out(self, ident: str):
        """Do what a proposal proposed, as the user's decision: the call is
        made in act mode whatever the switch says, and the proposal is done."""
        proposal = self.proposal(ident)
        mode, self.mode = self.mode, "act"
        try:
            answer = self.call(proposal.tool, proposal.arguments)
        finally:
            self.mode = mode
        proposal.status = "done"
        return answer

    def _plugin(self, path: str):
        from .. import plugins
        try:
            return plugins.get(path)
        except KeyError:
            near = index.search(path.replace("/", " "), limit=5)
            hint = ", ".join(e["path"] for e in near) or "find_plugins lists them"
            raise ToolError(f"no plugin {path!r}; perhaps {hint}") from None

    def _options(self, cls) -> Dict[str, List[tuple]]:
        """Each field's list of names, as ``(value, label)``: a preset's
        saved names, a field's choices.  The one list `describe_plugin`
        shows and `_named` checks against."""
        from .. import presets as store
        from ..batch import _flat_specs
        out: Dict[str, List[tuple]] = {}
        for name, spec in _flat_specs(cls.specs()).items():
            info = spec.info
            try:
                if info.kind == "preset" and info.store is not None:
                    options = [(n, n) for n in store.names(info.store())]
                elif info.choices is not None:
                    raw = info.choices() if callable(info.choices) else info.choices
                    options = [(str(c[0]), str(c[1])) if isinstance(c, (tuple, list))
                               else (str(c), str(c)) for c in raw]
                else:
                    continue
            except Exception:           # a list that needs a session to be made
                continue
            if options:
                out[name] = options
        return out

    def _named(self, cls, values: Dict[str, Any]) -> Dict[str, Any]:
        """``values`` with each name from a list -- a preset, one of a
        field's choices -- made the entry it means.  An unknown name used to
        pass and be ignored: "Nuclear pores" for the preset "Nuclear pores
        (Nup96)" filled nothing, and Simulate made its demo scene.  So: the
        name exactly, or a choice's label as the form shows it; else the one
        entry that contains it, case aside; else a refusal listing them."""
        options = self._options(cls)
        out = dict(values)
        for name, value in values.items():
            if name in options and isinstance(value, str) and value:
                out[name] = _pick(name, value, options[name])
        return out

    def _settings(self, cls, values: Optional[Dict[str, Any]]):
        """Settings from flat dotted values, refusing a name the plugin does
        not have -- `settings_from` drops it silently, which is right for a
        file saved by an older version and wrong for a model that guessed."""
        from ..batch import Problem, _check_values, _flat_specs
        from ..plugins import settings_from
        values = self._named(cls, dict(values or {}))
        problems: List[Problem] = []
        _check_values(values, _flat_specs(cls.specs()), cls.path, problems)
        errors = [p.message for p in problems if p.level == "error"]
        if errors:
            raise ToolError("; ".join(errors) + ".  describe_plugin lists the fields.")
        settings = settings_from(cls.Settings, values)
        # what the form does on an edit: the plugin's `react` fills other
        # fields -- a preset fills every setting.  Without it a preset named
        # here was silently ignored, and Simulate made its demo scene.  The
        # values given win over what was filled, as an edit after the preset.
        filled: Dict[str, Any] = {}
        plugin = cls()
        for name in values:
            try:
                filled.update(plugin.react(name, settings) or {})
            except (ValueError, TypeError):
                pass                       # as the panel's `_react`
        if filled:
            settings = settings_from(cls.Settings, {**filled, **values})
        return settings

    def _in_output(self, cls, values: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """``values`` with each file to write that is given relative made
        absolute under the output folder: the plugin would otherwise write it
        relative to wherever the server happened to start."""
        from ..batch import _flat_specs
        out = dict(values or {})
        for name, spec in _flat_specs(cls.specs()).items():
            value = out.get(name)
            if spec.info.kind == "save_file" and isinstance(value, str) and value \
                    and not Path(value).expanduser().is_absolute():
                out[name] = str(self.output / value)
        return out

    def _allowed(self, path: Path) -> Optional[str]:
        """Why ``path`` may not be written, or None.

        Anywhere the user can write (2026-12: a picture saved where the user
        chose was refused as "outside the output folder", and the script the
        assistant wrote around that refusal overwrote the user's pictures), but
        only files of the kinds SMAPpy writes, and never in a hidden or a
        system folder: a file named by a page or a log the model read must not
        become a script or a setting that runs later.  Whether a file already
        there is replaced is asked separately (`_settle_writes`)."""
        why = None if _within(path, self.output) else _forbidden_place(path)
        if why:
            return why
        if path.suffix.lower() not in WRITABLE_SUFFIXES:
            return (f"{path.name}: SMAPpy writes only data, pictures and tables "
                    f"({', '.join(sorted(WRITABLE_SUFFIXES))})")
        return None

    def _data_files(self, values: Dict[str, Any], specs) -> set:
        """The files a call reads and the session has open: never written over, whoever asks."""
        named = [values.get(name) for name, spec in specs.items() if spec.info.kind == "open_file"]
        named += [f.path for f in getattr(self.session, "files", [])]
        return {Path(v).expanduser().resolve() for v in named
                if isinstance(v, str) and v.strip() and Path(v).expanduser().is_absolute()}

    def _write_fields(self, cls, settings, relative: bool = True) -> List[tuple]:
        """``(field, path)`` for each file ``settings`` will write, refused where
        `_allowed` says or, for an export, left empty.  ``relative=False``
        refuses a relative path too: a chain's steps are read as written, and a
        relative path there is relative to wherever the server started."""
        from ..plugins import settings_values
        from ..batch import _flat_specs
        specs = _flat_specs(cls.specs())
        values = settings_values(settings)
        data = self._data_files(values, specs)
        out: List[tuple] = []
        for name, spec in specs.items():
            if spec.info.kind != "save_file":
                continue
            value = values.get(name)
            if not value:
                if cls.path.startswith("File/Export/"):
                    raise ToolError(f"{cls.path} writes a file: set {name} to a path -- "
                                    f"the folder the user asked for, else under {self.output}")
                continue
            path = Path(str(value)).expanduser()
            if not path.is_absolute():
                if not relative:
                    raise ToolError(f"{name}: give the file as an absolute path")
                path = self.output / path
            why = self._allowed(path)
            if why:
                raise ToolError(f"{name}: {why}")
            if path.resolve() in data:
                raise ToolError(f"{name}: {path} is data this call reads or the session has "
                                "open; write the result under another name")
            out.append((name, path))
        return out

    def _writes(self, cls, settings, relative: bool = True) -> List[Path]:
        return [path for _, path in self._write_fields(cls, settings, relative)]

    def _trial_writes(self, writes: Sequence[Path]) -> bool:
        """Whether a run on a copy that writes ``writes`` is still a trial in
        suggest mode: every file inside the assistant's own folder.

        A trial that wrote anything used to become a proposal, so a bead fit
        whose registration file the next step needed could not be tried; the
        assistant then imported SMAPpy's functions into a script of its own,
        which suggest mode did not see and the session's history did not keep
        (usage logs, 2026-12).  Its own folder is its scratch: nothing the
        user's session reads is written there.  Anywhere else stays the
        user's to agree to."""
        folder = self._own_folder()
        if folder is None or not writes:
            return False
        return all(_within(path, folder) for path in writes)

    def _own_folder(self) -> Optional[Path]:
        folder = self.own_folder() if callable(self.own_folder) else self.own_folder
        return None if folder is None else Path(folder).expanduser()

    def _settle_writes(self, cls, settings, relative: bool = True):
        """Before a run that writes: ``(settings, notes)`` with every file that is
        there already either overwritten -- the user said so in SMAPpy's own
        dialog (`ask_overwrite`, never the model's word) -- or kept, and the run
        writing under the next free name (`overwrite.free_name`).  Without a
        window to ask in, kept.  Cancelled: a ToolError, nothing run.  A file
        this assistant or this session wrote is written again without asking."""
        from .. import overwrite
        fields = self._write_fields(cls, settings, relative)
        known = self._wrote | overwrite._written(self.session) | overwrite._confirmed
        there = [(name, path) for name, path in fields
                 if path.is_file() and path.resolve() not in known]
        if not there:
            return settings, []
        answer = "keep" if self.ask_overwrite is None else self.ask_overwrite(
            [path for _, path in there])
        if answer is None or answer == "cancel":
            raise ToolError("not run: the user cancelled -- "
                            + ", ".join(str(p) for _, p in there) + " exists")
        if answer == "overwrite":
            overwrite.remember(self.session, [p for _, p in there])
            return settings, [f"overwrote {p} (the user agreed)" for _, p in there]
        new = overwrite.renamed(there)
        notes = [f"{old} exists and was kept; written as {path.name}"
                 for (_, old), (_, path) in zip(there, new)]
        return overwrite.with_paths(settings, new), notes

    def _will_write(self, paths: Sequence[Path]) -> None:
        """The files a run is about to write: their folders made, and they
        kept as the assistant's, so that a second run may write them again."""
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._wrote.add(path.resolve())

    def _keep(self, path: str, applied: bool, result) -> Kept:
        """Keep ``result`` for `figure`, letting the oldest go past
        `MAX_RESULTS` of them or `MAX_RESULT_BYTES` held by them; the one
        just made always stays, whatever it holds."""
        try:
            nbytes = held_bytes(result, self._shared_arrays())
        except Exception:                      # an estimate must never fail a run
            nbytes = 0
        kept = Kept(f"r{next(self._ids)}", path, applied, result, nbytes)
        self.results.append(kept)
        while len(self.results) > MAX_RESULTS:
            self._drop(self.results[0], "only the newest "
                       f"{MAX_RESULTS} results are kept")
        while (len(self.results) > 1
               and sum(k.nbytes for k in self.results) > MAX_RESULT_BYTES):
            self._drop(self.results[0], "kept results are held to "
                       f"{MAX_RESULT_BYTES / 2 ** 30:g} GB of memory")
        return kept

    def _drop(self, kept: Kept, why: str) -> None:
        self.results.remove(kept)
        self._let_go[kept.id] = f"{kept.path}, let go: {why}"

    def _shared_arrays(self) -> set:
        """The ids of the arrays the session's table holds, which a result
        applied to it holds too and letting it go would not free."""
        out: set = set()
        try:
            for value in vars(self.session.locs).values():
                for array in (value.values() if isinstance(value, dict) else (value,)):
                    if isinstance(array, np.ndarray):
                        while isinstance(array.base, np.ndarray):
                            array = array.base
                        out.add(id(array))
        except Exception:
            pass
        return out

    def _kept_summary(self) -> Dict[str, Any]:
        return {"n": len(self.results),
                "memory_mb": round(sum(k.nbytes for k in self.results) / 2 ** 20, 1),
                "limit_mb": round(MAX_RESULT_BYTES / 2 ** 20)}

    def _answer(self, kept: Kept, seconds: float) -> Dict[str, Any]:
        result = kept.result
        plots = result.figures()
        return {"result": kept.id, "plugin": kept.path,
                "applied": kept.applied, "seconds": round(seconds, 2),
                "text": result.text or "", "warnings": list(getattr(result, "warnings", []) or []),
                "data": _plain(result.data or {}),
                "values": _plain(getattr(result, "values", None) or {}),
                "changed_table": result.locs is not None or bool(result.files),
                "written": str(result.written) if result.written else None,
                "figures": [{"index": i, "name": p.name or "main"}
                            for i, p in enumerate(plots)]}

    def _shown(self, layer: int) -> Dict[str, Any]:
        """How many rows the layer's table has and how many pass its filter:
        blinks when it is grouped, as the plugins that read it see them.
        While they are being merged the table is empty, which is not a count
        of 0: a model that read 0 took it for the answer (usage logs, 2026-12)."""
        try:
            if self._merging(layer):
                return {"rows": None, "shown": None, "rows_are": "blinks",
                        "merging": MERGING}
            ctx = self.session.context(layer)
            return {"rows": len(ctx.locs), "shown": int(ctx.selection.mask.sum()),
                    "rows_are": "blinks" if self.session.layers[layer].grouped
                    else "localizations"}
        except Exception as error:
            return {"shown": None, "why": f"{type(error).__name__}: {error}"}

    def _merging(self, layer: int) -> bool:
        """Whether the layer shows nothing yet: its blinks are being merged."""
        entry = self.session.layers[layer]
        return not entry.is_image and entry.state.waiting

    def _refuse_while_merging(self, layers) -> None:
        if any(self._merging(i) for i in layers):
            raise ToolError(MERGING)

    def _layer(self, layer: int):
        layers = self.session.layers
        if not 0 <= layer < len(layers):
            raise ToolError(f"no layer {layer}; there are {len(layers)} (0..{len(layers) - 1})")
        return layers[layer]

    def _image(self, image):
        """An opened image by its index in session_state's 'images' or its name."""
        images = self.session.images
        if isinstance(image, int) or str(image).strip().isdigit():
            i = int(image)
            if not 0 <= i < len(images):
                raise ToolError(f"no image {i}; there are {len(images)}")
            return images[i]
        found = [im for im in images if im.name == image]
        if not found:
            names = ", ".join(repr(im.name) for im in images) or "none: load one"
            raise ToolError(f"no image {image!r}; there are {names}")
        return found[0]

    def _image_entry(self, image) -> Dict[str, Any]:
        x0, y0, x1, y1 = image.bounds
        return {"index": next((i for i, im in enumerate(self.session.images)
                               if im is image), None),
                "name": image.name, "kind": image.kind, "frames": image.n_frames,
                "pixel_nm": round(float(image.pixelsize), 3),
                "bounds_nm": [round(float(v), 1) for v in (x0, y0, x1, y1)]}

    def _layer_entry(self, layer) -> Dict[str, Any]:
        """A layer's name and how it is shown, as set_layer takes it."""
        out = {"name": layer.name, "visible": bool(layer.visible),
               "display": _plain(dataclasses.asdict(layer.get_display()))}
        if layer.is_image:
            out["image"] = layer.image.name if not layer.image.is_empty else None
        else:
            out["render"] = _plain(dataclasses.asdict(layer.state.settings))
        return out

    def _drawn_roi(self) -> Optional[Dict[str, Any]]:
        """The ROI drawn in the 2D view, as set_roi takes it, and how much of
        each layer it holds; None when none is drawn."""
        region = self.session.roi
        if region is None:
            return None
        out: Dict[str, Any] = {"kind": region.kind}
        if region.kind == "circle":
            out["center"] = [round(float(v), 1) for v in region.points[0]]
            out["radius"] = round(float(region.radius), 1)
        elif region.kind == "rect":
            x0, y0, x1, y1 = region.bounds
            out["corners"] = [[round(float(x0), 1), round(float(y0), 1)],
                              [round(float(x1), 1), round(float(y1), 1)]]
        elif region.kind == "line":
            out["ends"] = [[round(float(v), 1) for v in end] for end in region.ends()]
            out["width"] = round(float(region.width), 1)
        elif region.kind == "ellipse":
            out["center"] = [round(float(v), 1) for v in region.points[0]]
            out["semi_axes"] = [round(float(v), 1) for v in region.axes]
            out["tilt_deg"] = round(float(region.tilt), 1)
        else:
            out["vertices"] = [[round(float(v), 1) for v in p] for p in region.points]
        out["bounds_nm"] = [round(float(v), 1) for v in region.bounds]
        out["center_nm"] = [round(float(v), 1) for v in region.center]
        layers = [i for i, lay in enumerate(self.session.layers) if not lay.is_image]
        if layers and not self.session.axes(layers[0]).is_default:
            # drawn on a picture of other attributes (photons against frame):
            # its coordinates are that picture's, not nm
            out["coordinates"] = "the view's own axes, not x_nm / y_nm"
        out["shown_in_roi"] = {i: self._shown(i).get("shown") for i in layers}
        return out

    def _values_table(self, layer: int, where: str, roi: Optional[int]):
        """The rows read_values reads, ``(locs, mask, what)``: the layer's table
        as it shows it (blinks when grouped) and which rows count."""
        self._layer(layer)
        if roi is not None:
            project = self.session.rois
            found = next((r for r in project.rois.values() if r.number == roi), None)
            if found is None:
                numbers = sorted(r.number for r in project.rois.values())
                raise ToolError(f"no ROI {roi} in the ROI manager; there are "
                                f"{', '.join(map(str, numbers)) or 'none'}")
            # the ROI's rows of its file, each layer's filter over them; the
            # drawn ROI does not narrow a manager ROI (docs/regions.md)
            locs, selection = project.region_context(found).table(layer)
            mask = (np.asarray(selection.mask, dtype=bool) if where != "all"
                    else np.ones(len(locs), dtype=bool))
            return locs, mask, f"ROI {roi} of the ROI manager ({project.describe(found)})"
        locs, selection = self.session.context(layer).table(layer)
        if where == "all":
            return locs, np.ones(len(locs), dtype=bool), "the whole table, no filter"
        what = "the layer's filter"
        if self.session.roi is not None:
            what += f" inside the drawn {self.session.roi}"
        return locs, np.asarray(selection.mask, dtype=bool), what

    # ------------------------------------------------------------------ reading
    @tool("What is open: the files, the table's attributes (`columns`), where the data lie "
          "(extent_nm) and, in the GUI, what the 2D view shows, each layer's "
          "filter and grouping and how many localizations it shows, the ROI "
          "drawn in the 2D view ('roi': its shape and how many each layer shows "
          "inside it) and how many ROIs the ROI manager holds, "
          "what can be undone, the results kept (and the memory they hold), the mode and the output "
          "folder, and which SMAPpy window you are connected to ('window').  Call it "
          "first, after anything that changes the session, and after a note that "
          "you were moved to another window.")
    def session_state(self) -> Dict[str, Any]:
        s = self.session
        locs = s.locs
        layers = []
        for i, layer in enumerate(s.layers):
            if layer.is_image:
                layers.append({"index": i, "kind": "image", **self._layer_entry(layer)})
                continue
            layers.append({"index": i, "grouped": layer.grouped,
                           "files": layer.files, "filter": {
                               k: list(v) for k, v in layer.ranges.items()},
                           **_inverted(layer),
                           **self._layer_entry(layer), **self._shown(i)})
        rois = getattr(s, "_rois", None)
        extent = None
        if len(locs):
            (x0, x1), (y0, y1) = s.full_view(margin_fraction=0)
            extent = {"x": [round(float(x0), 1), round(float(x1), 1)],
                      "y": [round(float(y0), 1), round(float(y1), 1)]}
        view = None
        if self.viewer is not None:
            (x0, x1), (y0, y1), pixel = self.viewer.current()
            view = {"x_nm": [round(x0, 1), round(x1, 1)],
                    "y_nm": [round(y0, 1), round(y1, 1)], "pixel_nm": round(pixel, 3)}
        return {
            "mode": self.mode, "output_folder": str(self.output),
            # where a try on a copy may write files in suggest mode too
            "own_folder": str(self._own_folder()) if self._own_folder() else None,
            # the code that runs, wherever it was installed: read and grep it
            "smappy": {"version": _version(), "source": str(source_folder())},
            "files": [{"number": n, "name": f.name, "path": f.path, "n": f.n,
                       "frame_time_ms": f.frame_time_ms} for n, f in enumerate(s.files)],
            "n_localizations": len(locs),
            "columns": list(locs.columns) if len(locs) else [],
            "extent_nm": extent,
            **({"view": view} if view is not None else {}),
            "layers": layers,
            "images": [self._image_entry(im) for im in s.images if not im.is_empty],
            # the one ROI drawn in the 2D view, which every plugin's selection
            # is cut to; not the ROI manager's ROIs, which are counted apart
            "roi": self._drawn_roi(),
            "roi_manager_rois": (len(rois.rois) if rois is not None
                                 and hasattr(rois, "rois") else 0),
            "undo": s.undo_labels()[-5:],
            "results": [{"result": k.id, "plugin": k.path, "applied": k.applied,
                         "memory_mb": round(k.nbytes / 2 ** 20, 1)}
                        for k in self.results[-10:]],
            "results_kept": self._kept_summary(),
            "proposals": len(self.proposals),
            **({"windows": list(self.windows)} if self.windows is not None else {}),
            **({"window": self.window()} if self.window is not None else {}),
        }

    @tool("Every plugin and saved chain, a line each: its path (as run_plugin "
          "takes it), the name the GUI shows in brackets where it differs, what "
          "it does and, where it has several methods, its choice of them.  Read "
          "it once at the start: it is the overview a question is matched "
          "against, and find_plugins then finds what the lines do not say.  A "
          "prefix narrows it: 'Analysis/Drift', 'File'.",
          prefix={"type": "string", "description": "the start of a path"})
    def list_plugins(self, prefix: str = "") -> str:
        return index.catalog(prefix) or f"no plugin's path starts with {prefix!r}"

    @tool("Search every plugin's and panel's help page, section by section, "
          "and every setting's label, help and choices -- where a plugin's "
          "methods and modes are named.  Give several phrasings of the question "
          "at once (queries): the user's own words, the field's terms "
          "(fiducial, registration, drift, segmentation), and the parts of the "
          "question on their own; the names a Glossary entry gives are searched "
          "too.  Each hit comes with the sentences that matched, by section, "
          "found_by (how many phrasings found it) and its main settings, enough "
          "for a first run_plugin.  When the sentences name a word you did not "
          "use (markers, picked, regions), search again with it.  Words after "
          "'without', 'no' or 'not' count for none.  Candidates, not an answer: "
          "read_doc every plausible one and judge what it is for and needs "
          "against the question and the data; take none that does not fit, and "
          "say why you chose one over a close alternative.  Ask it before "
          "computing something with code of your own: a plugin is tested, "
          "recorded and runs again in the GUI.  What no plugin does, beyond "
          "plumbing, a plot or a summary statistic, is proposed to the user "
          "before you write it.",
          queries={"type": "array", "items": {"type": "string"},
                   "description": "two to five phrasings, e.g. ['drift from selected "
                                  "origamis', 'drift correction fiducial markers', "
                                  "'undrift from picked']"},
          query={"type": "string", "description": "one phrasing, if only one"},
          limit={"type": "integer", "description": "how many, default 8"})
    def find_plugins(self, queries: Optional[List[str]] = None, query: str = "",
                     limit: int = 8) -> List[Dict[str, Any]]:
        asked = [q for q in (list(queries or []) + [query]) if q and q.strip()]
        if not asked:
            raise ToolError("give queries: a few phrasings of the question")
        found: List[Dict[str, Any]] = index.search(asked, limit)
        for entry in found:
            if entry["kind"] == "plugin":
                settings = _sketch(entry["path"])
                if settings is not None:
                    entry["settings"] = settings
        return found

    @tool("A plugin's settings as run_plugin takes them -- flat dotted names "
          "with type, default, unit, range, choices and help; under 'options' "
          "the names a field may take (a preset's saved names, a choice's "
          "values) -- whether it "
          "changes the table, which table it reads, and what its form says "
          "about these settings on this session (values on auto, a warning).",
          path={"type": "string", "description": "the plugin's path"},
          settings={"type": "object", "description": "values to describe it with"})
    def describe_plugin(self, path: str, settings: Optional[Dict[str, Any]] = None
                        ) -> Dict[str, Any]:
        from ..batch import describe_plugin
        cls = self._plugin(path)
        values = self._settings(cls, settings)
        out: Dict[str, Any] = {"fields": describe_plugin(path),
                               # what a field may be: a preset's names, its
                               # choices (value: label) -- never guess one
                               "options": {
                                   name: {v: l for v, l in options} if any(
                                       v != l for v, l in options) else [v for v, _ in options]
                                   for name, options in self._options(cls).items()},
                               "changes_table": bool(cls().changes_locs_for(values)),
                               "per_region": bool(getattr(cls, "per_region", False)),
                               "reads": cls.grouping or "the table the layer shows"}
        try:
            state = cls().describe(self.session.context(0), values)
        except Exception as error:      # a form's hook failing is not the call's
            state = None
            out["form"] = f"could not describe: {type(error).__name__}: {error}"
        if state is not None:
            out["form"] = {k: _plain(v) for k, v in (
                ("auto", state.hints), ("unused", [n for n, on in state.active.items() if not on]),
                ("hidden", [n for n, on in state.shown.items() if not on]),
                ("choices", {k: list(v) for k, v in state.choices.items()}))}
            if state.notice is not None:
                out["form"]["notice"] = state.notice.text
        return out

    @tool("A plugin's or a panel's help page, as Markdown: what it does, how "
          "it works, the maths, notes on choosing each setting, what a good "
          "and a bad result look like, references.  Panels are 'Panels/<name>'; "
          "'Panels/Glossary' explains the field's words.  A long page comes back "
          "as its opening and a list of its sections: ask for the one you need "
          "with section (a heading, e.g. 'Controls' or 'zoom'); 'all' for the whole.",
          path={"type": "string", "description": "a plugin's path or 'Panels/...'"},
          section={"type": "string",
                   "description": "a heading of the page, or a word in one; 'all' for the whole page"})
    def read_doc(self, path: str, section: str = "") -> str:
        from .. import docs
        panels = docs.panels()
        if path in panels:
            head, body = "", docs.read_page(panels[path].file).body
        else:
            cls = self._plugin(path)
            page = docs.page_for(cls)
            if not page.written:
                raise ToolError(f"{path} has no page; read_source shows its code")
            head = f"# {cls.name or path}\n\n`{path}`, version {cls.version}.  {cls.description}\n\n"
            body = page.body
        if section and section.strip().lower() != "all":
            return head + page_section(body, section)
        if not section and len(body) > LONG_PAGE:
            return head + page_outline(body)
        return head + body

    @tool("The source code: a plugin's module (by its path), or any module, "
          "class or function of smappy by its dotted name "
          "('smappy.rcc', 'smappy.rcc.estimate_drift_rcc').  The code is "
          "the authority on what is computed.  Long modules come in parts: "
          "pass the offset the answer gives.",
          name={"type": "string", "description": "a plugin path or a dotted name"},
          offset={"type": "integer", "description": "the character to start at"})
    def read_source(self, name: str, offset: int = 0) -> Dict[str, Any]:
        import importlib
        target = None
        if "/" in name:
            target = inspect.getmodule(self._plugin(name))
        else:
            if not name.startswith("smappy"):
                raise ToolError("a dotted name of smappy's, starting 'smappy.'")
            from .. import docs
            try:
                target = importlib.import_module(name)
            except ImportError:
                try:
                    target = docs.resolve(name)
                except Exception:
                    raise ToolError(f"no module, class or function {name!r}") from None
        try:
            text = inspect.getsource(target)
            file = inspect.getsourcefile(target)
        except (TypeError, OSError):
            raise ToolError(f"{name} has no Python source (a compiled extension?)") from None
        part = text[offset:offset + MAX_SOURCE]
        out = {"file": file, "text": part, "length": len(text)}
        if offset + MAX_SOURCE < len(text):
            out["next_offset"] = offset + MAX_SOURCE
        return out

    @tool("SMAPpy's public Python functions and classes that match a question "
          "in words, best first: dotted name, signature and the first sentence "
          "of its docstring.  Ask it before writing code of your own -- the "
          "plugins are thin wrappers over functions like these, which take "
          "arrays and are tested (beads.select_beads: which beads to trust; "
          "group.combine: one row per id) -- and call them rather than "
          "rewriting them in numpy; read_source shows one.  Several queries "
          "in one call, a list each.  Generated from the code without importing it; "
          "candidates by shared words, as find_plugins'.",
          queries={"type": "array", "items": {"type": "string"},
                   "description": "e.g. ['which beads are bad', 'link into tracks']"},
          limit={"type": "integer", "description": "how many per query, default 8"})
    def find_functions(self, queries: Sequence[str], limit: int = 8
                       ) -> List[Dict[str, Any]]:
        from . import functions
        if isinstance(queries, str):
            queries = [queries]
        return [{"query": q, "found": functions.search(q, limit)} for q in queries]

    @tool("A figure of a result, as a picture.",
          result={"type": "string", "description": "the result's id, e.g. 'r3'"},
          index={"type": "integer", "description": "which figure, 0 the main one"})
    def figure(self, result: str, index: int = 0) -> Image:
        kept = next((k for k in self.results if k.id == result), None)
        if kept is None and result in self._let_go:
            raise ToolError(f"{result} ({self._let_go[result]}); run it again "
                            "for its figures")
        if kept is None:
            raise ToolError(f"no result {result!r}; the kept ones are "
                            f"{', '.join(k.id for k in self.results) or 'none'}")
        plots = kept.result.figures()
        if not 0 <= index < len(plots):
            raise ToolError(f"{result} has {len(plots)} figure(s)")
        from .. import figures
        import matplotlib.pyplot as plt
        made = figures.render(plots[index])
        buffer = io.BytesIO()
        try:
            made.savefig(buffer, format="png", dpi=FIGURE_DPI)
        finally:
            plt.close(made)
        return Image(buffer.getvalue(), f"{kept.path}: {plots[index].name or 'main'}")

    @tool("Let go of kept results, freeing the memory they hold (session_state's "
          "'results_kept'): the ones named, or all.  Their figures can no longer "
          "be asked for; nothing in the session changes.  Results are let go "
          "on their own past a limit, the newest always kept; call this when "
          "the user is short of memory, or after heavy runs (PSF calibrations, "
          "fits) whose figures you no longer need.",
          results={"type": "array", "items": {"type": "string"},
                   "description": "ids, e.g. ['r3', 'r4']; all if left out"})
    def forget_results(self, results: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        if results is None:
            gone = list(self.results)
        else:
            unknown = [r for r in results if r not in {k.id for k in self.results}]
            if unknown:
                raise ToolError(f"no kept result {', '.join(unknown)}; the kept ones "
                                f"are {', '.join(k.id for k in self.results) or 'none'}")
            gone = [k for k in self.results if k.id in set(results)]
        for k in gone:
            self._drop(k, "forget_results")
        return {"forgotten": [k.id for k in gone],
                "freed_mb": round(sum(k.nbytes for k in gone) / 2 ** 20, 1),
                **{"kept_" + key: value for key, value in self._kept_summary().items()}}

    @tool("A picture of the localizations as the view would render them: "
          "the visible layers with their filters, a scale bar.",
          pixelsize_nm={"type": "number", "description": "the picture's pixel"},
          region={"type": "string", "enum": ["view", "roi", "all"],
                  "description": "default 'all'"})
    def picture(self, pixelsize_nm: Optional[float] = None, region: str = "all") -> Image:
        from .. import plugins
        if not len(self.session.locs):
            raise ToolError("no localizations: load a file or simulate first")
        self._refuse_while_merging(i for i, each in enumerate(self.session.layers)
                                   if each.visible)
        cls = plugins.get("File/Export/Image")
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "view.png"
            settings = cls.Settings(path=str(target), region=region,
                                    pixelsize_nm=pixelsize_nm)
            self.session.scratch().run(cls(), settings)
            written = sorted(Path(folder).glob("*.png"))
            if not written:
                raise ToolError("the picture was not written")
            return Image(written[0].read_bytes(), "the view")

    @tool("The localizations' values of some attributes, as numbers: for each "
          "column how many, how many distinct (n_unique: the clusters or tracks "
          "an id column such as cluster_id names; -1 is none, counted in "
          "n_none), min, max, mean, median, std "
          "and a histogram.  Which rows: by default those the layer shows -- its "
          "filter, cut to the ROI drawn in the 2D view (session_state's 'roi') "
          "and the 3D box, exactly what a plugin run on the layer reads; "
          "where='all' the layer's whole table; roi=<number> an ROI of the ROI "
          "manager instead, with the layer's filter.  Rows are blinks on a "
          "grouped layer.  plot=true answers with a picture of the histograms, "
          "the numbers in its caption.",
          columns={"type": "array", "items": {"type": "string"},
                   "description": "attributes, e.g. ['frame'] or ['cluster_id']"},
          layer={"type": "integer", "description": "default 0"},
          where={"type": "string", "enum": ["selection", "all"],
                 "description": "default 'selection'"},
          roi={"type": "integer", "description": "an ROI of the ROI manager, by number"},
          bins={"type": "integer", "description": "histogram bins, default 50; "
                "an integer column with fewer distinct values gets one per value"},
          range={"type": "array", "items": {"type": "number"},
                 "description": "[lo, hi] of the histogram"},
          values={"type": "boolean",
                  "description": "also the values themselves (up to 5000 rows)"},
          plot={"type": "boolean", "description": "a picture of the histograms"})
    def read_values(self, columns: List[str], layer: int = 0, where: str = "selection",
                    roi: Optional[int] = None, bins: int = 50,
                    range: Optional[List[float]] = None, values: bool = False,
                    plot: bool = False):
        if isinstance(columns, str):
            columns = [columns]
        if not columns:
            raise ToolError("name at least one column")
        where = _pick("where", where, [("selection", "selection"), ("all", "all")])
        if not len(self.session.locs):
            raise ToolError("no localizations: load a file or simulate first")
        self._layer(layer)
        self._refuse_while_merging([layer])
        locs, mask, what = self._values_table(layer, where, roi)
        missing = [c for c in columns if c not in locs]
        if missing:
            raise ToolError(f"no attribute {', '.join(map(repr, missing))}; the table "
                            f"has {', '.join(locs.columns)}")
        if bins < 1:
            raise ToolError("bins must be at least 1")
        n = int(mask.sum())
        if values and n > MAX_VALUES:
            raise ToolError(f"{n} rows: values come for up to {MAX_VALUES}; "
                            "narrow the filter or the ROI, or read the statistics")
        out: Dict[str, Any] = {"rows": n, "of": len(locs), "from": what,
                               "rows_are": "blinks" if self.session.layers[layer].grouped
                               else "localizations",
                               "columns": {}}
        drawn = []
        for column in columns:
            v = np.asarray(locs[column])[mask]
            entry, hist = _column_values(v, bins, range, column)
            if values:
                entry["values"] = _plain(v.tolist())
            out["columns"][column] = entry
            drawn.append((column, hist))
        if not plot:
            return out
        return Image(_histograms_png(drawn, what), json.dumps(out, default=str))

    @tool("Draw the ROI in the 2D view -- the one ROI every plugin's selection "
          "is cut to, and read_values' default rows -- or clear it.  Not an ROI "
          "of the ROI manager: those are many, kept with the file and measured "
          "one by one -- unless keep=true, which also adds it to the ROI manager "
          "as an ROI of its file, editable there (a change: act mode).  kind "
          "'rect' takes two corners, 'circle' a center and radius, 'ellipse' a "
          "center, axes and tilt, 'polygon' vertices, 'line' two ends and a "
          "width.  Positions in nm, as session_state's extent_nm.",
          kind={"type": "string", "enum": list(ROI_KINDS)},
          points={"type": "array", "items": {"type": "array", "items": {"type": "number"}},
                  "description": "[[x, y], ...] in nm: two corners, the center, the "
                                 "vertices or the two ends"},
          radius={"type": "number", "description": "a circle's, nm"},
          axes={"type": "array", "items": {"type": "number"},
                "description": "an ellipse's two semi-axes, nm: along tilt, then across"},
          tilt={"type": "number", "description": "an ellipse's first axis from x, degrees"},
          width={"type": "number", "description": "a line's, nm"},
          keep={"type": "boolean", "description": "also add it to the ROI manager"},
          clear={"type": "boolean", "description": "remove the drawn ROI"},
          reason={"type": "string", "description": "why, for the user (a proposal)"})
    def set_roi(self, kind: str = "", points: Optional[List[List[float]]] = None,
                radius: Optional[float] = None, width: Optional[float] = None,
                clear: bool = False, reason: str = "", axes: Optional[List[float]] = None,
                tilt: float = 0.0, keep: bool = False) -> Dict[str, Any]:
        from ..regions import Region
        if clear:
            region = None
        else:
            kind = _pick("kind", kind, [(k, k) for k in ROI_KINDS])
            try:
                pts = np.asarray(points if points is not None else [], dtype=float)
            except (TypeError, ValueError):
                raise ToolError("points are [[x, y], ...] in nm") from None
            if pts.ndim != 2 or pts.shape[1:] != (2,):
                raise ToolError("points are [[x, y], ...] in nm")
            need = {"rect": 2, "circle": 1, "ellipse": 1, "line": 2}.get(kind)
            if need is not None and len(pts) != need:
                raise ToolError(f"a {kind} takes {need} point(s), not {len(pts)}")
            if kind == "polygon" and len(pts) < 3:
                raise ToolError("a polygon takes at least 3 vertices")
            if kind == "circle":
                if not radius or radius <= 0:
                    raise ToolError("a circle needs a positive radius")
                region = Region.circle(pts[0], float(radius))
            elif kind == "line":
                if not width or width <= 0:
                    raise ToolError("a line needs a positive width")
                region = Region.line(pts[0], pts[1], float(width))
            elif kind == "ellipse":
                if axes is None or len(axes) != 2 or min(axes) <= 0:
                    raise ToolError("an ellipse needs axes: its two positive semi-axes")
                region = Region.ellipse(pts[0], float(axes[0]), float(axes[1]), float(tilt))
            elif kind == "rect":
                (x0, y0), (x1, y1) = pts
                if x0 == x1 or y0 == y1:
                    raise ToolError("a rect's corners must differ in x and in y")
                region = Region.rect(x0, y0, x1, y1)
            else:
                region = Region.polygon(pts)
        if not self._viewing() or (keep and not clear and not self._changing()):
            arguments: Dict[str, Any] = {"clear": True} if clear else {
                "kind": kind, "points": pts.tolist()}
            for name, value in (("radius", radius), ("width", width), ("axes", axes)):
                if value is not None and not clear:
                    arguments[name] = value
            if kind == "ellipse" and not clear:
                arguments["tilt"] = tilt
            if keep and not clear:
                arguments["keep"] = True
            return self._propose("set_roi", arguments, reason)
        self.session.set_roi(region)
        out: Dict[str, Any] = {"roi": self._drawn_roi()}
        if keep and region is not None:
            try:
                roi = self.session.rois.add_drawn(region)
            except (ValueError, KeyError) as error:
                raise ToolError(f"drawn, but not kept: {error}") from None
            self.session.changed("rois")
            out["kept"] = {"roi": roi.number,
                           "file": getattr(self.session.rois.sources.get(roi.file_id), "name", ""),
                           "shape": "ellipse" if roi.ellipse else "polygon"}
        return out

    # ------------------------------------------------------------------- trying
    @tool("Run a plugin.  apply=false (the default) tries it on a copy of the "
          "session: you get its text, numbers and figures and nothing "
          "changes.  apply=true runs it on the session -- in act mode; in "
          "suggest mode it becomes a proposal for the user, and so does a try "
          "that writes a file outside own_folder (session_state) -- never get "
          "round one by running SMAPpy from a script.  If the plugin "
          "has a question before it runs (a long run, say) you get the "
          "question: put it to the user, then call again with confirm=true.",
          path={"type": "string", "description": "the plugin's path"},
          settings={"type": "object",
                    "description": "flat dotted names, as describe_plugin lists them"},
          layer={"type": "integer", "description": "the layer it reads, default 0"},
          apply={"type": "boolean", "description": "change the session (act mode)"},
          confirm={"type": "boolean", "description": "the user answered the question"},
          reason={"type": "string", "description": "why, for the user (a proposal)"},
          look={"type": "string",
                "description": "a proposal: what the user should look at after the run"},
          check={"type": "string",
                 "description": "a proposal: a condition on the result's numbers, in "
                                "Filter ROIs' syntax ('drift_max_nm < 50'), only names "
                                "you saw in a run on a copy; shown after the user's run"})
    def run_plugin(self, path: str, settings: Optional[Dict[str, Any]] = None,
                   layer: int = 0, apply: bool = False, confirm: bool = False,
                   reason: str = "", look: str = "", check: str = "") -> Dict[str, Any]:
        cls = self._plugin(path)
        values = self._settings(cls, self._in_output(cls, settings))
        self._layer(layer)
        writes = self._writes(cls, values)
        trial = not apply and self._trial_writes(writes)
        writing = bool(writes) or path.startswith("File/Export/")
        if (apply or (writing and not trial)) and not self._changing():
            self._checkable(check)
            return self._propose("run_plugin", {"path": path, "settings": settings or {},
                                                "layer": layer, "apply": apply}, reason,
                                 look=look, check=check)
        plugin = cls()
        target = self.session if apply else self.session.scratch()
        if not confirm:
            question = plugin.preflight(target.context(layer, grouping=plugin.grouping),
                                        values)
            if question is not None:
                text = question if isinstance(question, str) else question.text
                choices = [] if isinstance(question, str) else [
                    {"label": c.label, "help": c.help,
                     "settings": _plain(c.settings) if c.settings is not None else None}
                    for c in question.choices]
                return {"question": text, "alternatives": choices,
                        "note": "nothing ran: ask the user, then call again with "
                                "confirm=true (and an alternative's settings if chosen)"}
        # a file already there: overwritten only on the user's word in SMAPpy's dialog,
        # else kept and the run's file named anew (`_settle_writes`)
        values, notes = self._settle_writes(cls, values)
        self._will_write(self._writes(cls, values))

        def noted(answer):
            if notes:
                answer["files"] = notes
            return answer
        if apply and layer == 0:
            later = self._through_panel(path, cls, values,
                                        answer=lambda kept, result: noted(kept))
            if later is not None:
                return later
        started = time.perf_counter()
        try:
            result = target.run(plugin, values, layer=layer)
        except ToolError:
            raise
        except Exception as error:
            raise ToolError(f"{path} failed: {type(error).__name__}: {error}\n"
                            + traceback.format_exc(limit=4)) from None
        return noted(self._answer(self._keep(path, apply, result), time.perf_counter() - started))

    def _through_panel(self, path: str, cls, values, answer=None) -> Optional[Later]:
        """An applied run made as the user makes it, in the GUI: its section
        or window shown, the settings in its form, its Run pressed, on its
        thread -- so the run is seen, can be stopped, and holds nothing.
        The answer comes when the run ends.  None headless, or where the
        GUI cannot (`runner`)."""
        if self.runner is None:
            return None
        started = time.perf_counter()
        pending = self.runner(path, cls, values)
        if pending is None:
            return None
        out = Later()

        def ended(result, why) -> None:
            if why is not None:
                out.fail(f"{path}: {why}")
                return
            kept = self._answer(self._keep(path, True, result), time.perf_counter() - started)
            out.resolve(answer(kept, result) if answer is not None else kept)
        pending.then(ended)
        return out

    @tool("Try a plugin over several values of one setting, on copies of the "
          "session: each value's numbers side by side.  Nothing changes.",
          path={"type": "string", "description": "the plugin's path"},
          field={"type": "string", "description": "the setting to vary, dotted"},
          values={"type": "array", "description": "the values to try"},
          settings={"type": "object", "description": "the other settings"},
          layer={"type": "integer", "description": "the layer it reads, default 0"})
    def scan(self, path: str, field: str, values: List[Any],
             settings: Optional[Dict[str, Any]] = None, layer: int = 0) -> Dict[str, Any]:
        from ..batch import scalars
        if not values:
            raise ToolError("no values to try")
        cls = self._plugin(path)
        rows = []
        for value in values:
            each = self._settings(cls, {**(settings or {}), field: value})
            if self._writes(cls, each):
                raise ToolError("a scan writes no files: leave the file settings empty")
            started = time.perf_counter()
            try:
                result = self.session.scratch().run(cls(), each, layer=layer)
            except Exception as error:
                rows.append({field: value, "error": f"{type(error).__name__}: {error}"})
                continue
            kept = self._keep(path, False, result)
            rows.append({field: value, "result": kept.id,
                         "seconds": round(time.perf_counter() - started, 2),
                         "text": (result.text or "").split("\n")[0],
                         **{k: _plain(v) for k, v in scalars(result.data or {}).items()}})
        return {"plugin": path, "field": field, "rows": rows}

    @tool("Check a chain (YAML or JSON text, the format of docs/batch.md) "
          "without running it: the errors name the fields that do exist.",
          chain={"type": "string", "description": "the chain's text"})
    def validate_chain(self, chain: str) -> Dict[str, Any]:
        from ..batch import validate_chain
        spec = self._chain(chain)
        _, problems = validate_chain(spec)
        return {"ok": not any(p.level == "error" for p in problems),
                "problems": [str(p) for p in problems]}

    def _chain(self, text: str):
        import yaml
        from ..chain import ChainSpec
        try:
            raw = yaml.safe_load(text)
            return ChainSpec.from_dict(raw)
        except Exception as error:
            raise ToolError(f"not a chain: {type(error).__name__}: {error}") from None

    @tool("Run a chain of plugins as one, like run_plugin: apply=false tries "
          "it on a copy, apply=true runs it on the session (act mode).",
          chain={"type": "string", "description": "the chain's text"},
          apply={"type": "boolean", "description": "change the session (act mode)"},
          reason={"type": "string", "description": "why, for the user (a proposal)"},
          look={"type": "string",
                "description": "a proposal: what the user should look at after the run"},
          check={"type": "string",
                 "description": "a proposal: a condition on the result's numbers, as "
                                "run_plugin's"})
    def run_chain(self, chain: str, apply: bool = False, reason: str = "",
                  look: str = "", check: str = "") -> Dict[str, Any]:
        from ..batch import validate_chain
        from ..chain import chain_class
        spec = self._chain(chain)
        _, problems = validate_chain(spec)
        errors = [str(p) for p in problems if p.level == "error"]
        if errors:
            raise ToolError("the chain does not validate:\n" + "\n".join(errors))
        cls = chain_class(spec)
        writes = self._writes(cls, cls.Settings(), relative=False)
        trial = not apply and self._trial_writes(writes)
        if (apply or (writes and not trial)) and not self._changing():
            self._checkable(check)
            return self._propose("run_chain", {"chain": chain, "apply": apply}, reason,
                                 look=look, check=check)
        settings, notes = self._settle_writes(cls, cls.Settings(), relative=False)
        self._will_write(self._writes(cls, settings, relative=False))

        def with_steps(answer, result):
            steps = (result.data or {}).get("results", {})
            answer["steps"] = {key: {"text": r.text or "", "data": _plain(r.data or {})}
                               for key, r in steps.items()}
            answer.pop("data", None)
            if notes:
                answer["files"] = notes
            return answer

        if apply:
            later = self._through_panel(cls.path or "", cls, settings, with_steps)
            if later is not None:
                return later
        target = self.session if apply else self.session.scratch()
        started = time.perf_counter()
        try:
            result = target.run(cls(), settings)
        except Exception as error:
            raise ToolError(f"the chain failed: {type(error).__name__}: {error}") from None
        return with_steps(self._answer(self._keep(cls.path or "chain", apply, result),
                                       time.perf_counter() - started), result)

    # ----------------------------------------------------------------- changing
    @tool("Open a file into the session, as File > Open does: a localization "
          "table is opened (append=true adds it to what is open); an image of "
          "a few frames (a widefield snapshot, a few channels, a z-stack) is "
          "opened as image sources, one per channel, which no layer shows "
          "until set_layer puts one in a layer.  A long TIFF stack (more than "
          "50 frames) is taken for raw camera data, for a fitter, and not "
          "opened here; open_as='image' opens any TIFF as an image -- a "
          "time-lapse, a z-stack of many planes.",
          path={"type": "string", "description": "the file"},
          append={"type": "boolean", "description": "a table: add rather than replace"},
          open_as={"type": "string", "enum": ["auto", "image"],
                   "description": "a TIFF: by its frames (auto), or an image whatever "
                                  "its frames"},
          pixel_nm={"type": "number",
                    "description": "an image's pixel size, where the file has none"},
          reason={"type": "string", "description": "why, for the user (a proposal)"})
    def load(self, path: str, append: bool = False, pixel_nm: Optional[float] = None,
             open_as: str = "auto", reason: str = "") -> Dict[str, Any]:
        from ..gui.drops import IMAGE, LOCS, MAX_IMAGE_FRAMES, STACK, kind_of, undecided
        target = Path(path).expanduser()
        if not target.exists():
            raise ToolError(f"no file {path}")
        if open_as not in ("auto", "image"):
            raise ToolError("open_as is 'auto' or 'image'; raw data to fit goes to a "
                            "fitter: do_action('Localize/Fit file') in the GUI, or "
                            "run_plugin of a Localize/ fitter with source.path")
        kind = kind_of(target, open_as)
        if kind == STACK:
            frames = undecided(target)
            raise ToolError(
                f"{target.name} is taken for raw camera data (more than "
                f"{MAX_IMAGE_FRAMES} frames, or an acquisition folder): fit it with "
                "a fitter -- list_plugins('Localize'), its source.path set to this "
                "file -- rather than opening it"
                + (f".  With {frames} frames it may be an image (a time-lapse, a "
                   "z-stack): open_as='image' opens it as one" if frames else ""))
        if kind is None:
            raise ToolError(f"{target.name} is neither a localization table nor an "
                            "image SMAPpy reads")
        if not self._changing():
            arguments = {"path": path, "append": append}
            if pixel_nm is not None:
                arguments["pixel_nm"] = pixel_nm
            if open_as != "auto":
                arguments["open_as"] = open_as
            return self._propose("load", arguments, reason)
        if kind == IMAGE:
            try:
                images = load_images(target, pixel_nm)
            except Exception as error:
                raise ToolError(f"could not open {path}: {type(error).__name__}: "
                                f"{error}") from None
            for image in images:
                self.session.add_source(image)
            return {"images": [self._image_entry(im) for im in images],
                    "note": "opened as image sources; set_layer(layer=..., image=...) "
                            "shows one -- a layer number one past the last makes a "
                            "new image layer"}
        assert kind == LOCS
        try:
            info = self.session.load(target, append=append)
        except Exception as error:
            raise ToolError(f"could not open {path}: {type(error).__name__}: {error}") from None
        return {"loaded": info.name, "n": info.n, "state": self.session_state()}

    @tool("Set how a layer is shown -- anything the Render tab sets.  "
          "session_state lists each layer's 'display' (lut, contrast, gamma, "
          "invert, absolute, maximum, ...) and a localization layer's 'render' "
          "(mode, sigma, sigma_settings.factor, color_field, color_range, ...), "
          "and the opened 'images'.  Give only what changes, nested names "
          "dotted.  image= puts an opened image in an image layer; a layer "
          "number one past the last makes a new image layer for it.  Changes "
          "no data, so with the GUI attached it is made in suggest mode too.",
          layer={"type": "integer", "description": "default 0"},
          image={"type": ["string", "integer"],
                 "description": "an opened image: its name or its index in 'images'"},
          lut={"type": "string", "description": "the colour map, by group (for "
                 "intensity: one colour, several colours; for colouring by a "
                 "column: attribute): " + "; ".join(
                     f"{heading}: {', '.join(names)}" for heading, names in lut_groups())
                 + ".  'ids' is for a column that is an id (cluster_id, track_id, "
                 "tid, filenumber, channel): a colour per value from a hash of it, "
                 "neighbouring ids unrelated, -1 grey, no range; "
                 "display.ids_offset (0 to 1) seeds the hash, a new value new "
                 "colours"},
          contrast={"type": "number",
                    "description": "saturate 10^-contrast of the pixels: higher, darker"},
          visible={"type": "boolean"},
          name={"type": "string", "description": "the layer's name"},
          display={"type": "object", "description": "other display settings, by name"},
          render={"type": "object", "description": "a localization layer's render "
                  "settings, dotted names.  color_field may be a value measured per "
                  "region, drawn without writing it onto the localizations: "
                  "'per cluster_id › Region statistics › n_locs' (an id column's regions) "
                  "or 'ROIs › <evaluation> › <value>' (overlapping ROIs: their mean); "
                  "hide_missing true leaves out the localizations without a value "
                  "(outside every region) instead of drawing them grey"},
          reason={"type": "string", "description": "why, for the user (a proposal)"})
    def set_layer(self, layer: int = 0, image=None, lut: Optional[str] = None,
                  contrast: Optional[float] = None, visible: Optional[bool] = None,
                  name: Optional[str] = None, display: Optional[Dict[str, Any]] = None,
                  render: Optional[Dict[str, Any]] = None,
                  reason: str = "") -> Dict[str, Any]:
        from ..render import DisplaySettings
        layers = self.session.layers
        new = layer == len(layers) and image is not None
        target = None if new else self._layer(layer)
        chosen = None if image is None else self._image(image)
        if target is not None and chosen is not None and not target.is_image:
            raise ToolError(f"layer {layer} shows localizations; an image goes in an "
                            f"image layer, or in a new one: layer={len(layers)}")
        if render and (new or target.is_image):
            raise ToolError("render settings are a localization layer's; an image "
                            "layer has only display settings")
        shown = dict(display or {})
        if lut is not None:
            shown["lut"] = lut
        if contrast is not None:
            shown["contrast"] = contrast
        if "lut" in shown:
            try:
                lut_table(shown["lut"])
            except KeyError as error:
                raise ToolError(str(error.args[0])) from None
        base_display = DisplaySettings(lut="gray") if new else target.get_display()
        new_display = _replaced(base_display, shown, "display")
        new_render = (None if not render else
                      _replaced(target.state.settings, render, "render"))
        if new_render is not None and new_render.mode not in RENDER_MODES:
            raise ToolError(f"render.mode is one of {', '.join(RENDER_MODES)}")
        if not self._viewing():
            arguments = {k: v for k, v in (
                ("layer", layer), ("image", image), ("lut", lut), ("contrast", contrast),
                ("visible", visible), ("name", name), ("display", display),
                ("render", render)) if v is not None}
            return self._propose("set_layer", arguments, reason)
        if new:
            target = self.session.add_image(chosen, name)
        elif chosen is not None:
            target.show_image(chosen, 0)
        target.set_display(new_display)
        if new_render is not None:
            target.state.settings = new_render
        if visible is not None:
            target.visible = bool(visible)
        if name:
            target.name = name
        self.session.changed("layers" if new else "layer")
        return {"layer": self.session.layers.index(target), **self._layer_entry(target)}

    @tool("Set a layer's filter on an attribute (a column of the table): keep "
          "lo <= value <= hi; null for no bound.  remove=true takes the "
          "attribute's filter away.  invert=true keeps instead what this one "
          "filter throws away (outside the bounds, and NaN), the others as "
          "they are -- to look at what it removes; false turns it back, "
          "omitted leaves it as it is.",
          column={"type": "string", "description": "e.g. 'xy_err_nm'"},
          lo={"type": ["number", "null"]}, hi={"type": ["number", "null"]},
          layer={"type": "integer", "description": "default 0"},
          remove={"type": "boolean"},
          invert={"type": ["boolean", "null"]},
          reason={"type": "string", "description": "why, for the user (a proposal)"})
    def set_filter(self, column: str, lo: Optional[float] = None,
                   hi: Optional[float] = None, layer: int = 0, remove: bool = False,
                   invert: Optional[bool] = None,
                   reason: str = "") -> Dict[str, Any]:
        target = self._layer(layer)
        columns = list(self.session.locs.columns)
        if column not in columns and not remove:
            raise ToolError(f"no attribute {column!r}; the table has {', '.join(columns)}")
        if not self._viewing():
            arguments = {"column": column, "lo": lo, "hi": hi,
                         "layer": layer, "remove": remove}
            if invert is not None:
                arguments["invert"] = invert
            return self._propose("set_filter", arguments, reason)
        if remove:
            target.remove_bound(column)
        else:
            target.set_bound(column, lo, hi, invert)
        self.session.changed("layer")       # as the Render tab's own bounds do: redrawn
        return {"layer": layer, "filter": {k: list(v) for k, v in target.ranges.items()},
                **_inverted(target), **self._shown(layer)}

    @tool("Show a layer grouped (one row per blink: localizations in "
          "consecutive frames merged) or not.",
          on={"type": "boolean"}, layer={"type": "integer", "description": "default 0"},
          reason={"type": "string", "description": "why, for the user (a proposal)"})
    def set_grouped(self, on: bool, layer: int = 0,
                    reason: str = "") -> Union[Dict[str, Any], Later]:
        """As the Render tab's *merge blinks*: the change is announced, which
        is what starts the GUI's merge of a large table.  The answer then
        waits for the blinks, so that it can say how many there are."""
        self._layer(layer)
        if not self._viewing():
            return self._propose("set_grouped", {"on": on, "layer": layer}, reason)
        self.session.show_grouped(layer, on)
        self.session.changed("layer")

        def answer() -> Dict[str, Any]:
            return {"layer": layer, "grouped": on, **self._shown(layer)}

        if self.after_merge is None or not self._merging(layer):
            return answer()
        out = Later()
        self.after_merge(lambda: out.resolve(answer()),
                         lambda why: out.fail(f"could not merge blinks: {why}"))
        return out

    @tool("Move the user's 2D view: onto a point (x_nm, y_nm, with width_nm "
          "across), onto an ROI of the ROI manager by its number, or out to "
          "everything.  Changes no data, so it is made in suggest mode too.  "
          "picture(region='view') then shows what the user sees.",
          needs="viewer",
          x_nm={"type": "number"}, y_nm={"type": "number"},
          width_nm={"type": "number", "description": "how much to show across; "
                                                       "default: as now"},
          roi={"type": "integer", "description": "an ROI's number, from the ROI manager"},
          everything={"type": "boolean", "description": "show all the data"})
    def show(self, x_nm: Optional[float] = None, y_nm: Optional[float] = None,
             width_nm: Optional[float] = None, roi: Optional[int] = None,
             everything: bool = False) -> Dict[str, Any]:
        viewer = self.viewer
        given = sum((x_nm is not None or y_nm is not None, roi is not None, bool(everything)))
        if given != 1:
            raise ToolError("give one of: x_nm and y_nm, roi, everything=true")
        if everything:
            viewer.reset()
        elif roi is not None:
            project = self.session.rois
            found = next((r for r in project.rois.values() if r.number == roi), None)
            if found is None:
                numbers = sorted(r.number for r in project.rois.values())
                raise ToolError(f"no ROI {roi}; there are "
                                f"{', '.join(map(str, numbers)) or 'none'}")
            x0, y0, x1, y1 = project.region(found).bounds
            # a margin, so the ROI's outline is seen with what is around it
            mx, my = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
            viewer.frame((x0 - mx, x1 + mx), (y0 - my, y1 + my))
        else:
            if x_nm is None or y_nm is None:
                raise ToolError("a point needs both x_nm and y_nm")
            (x0, x1), (y0, y1), _ = viewer.current()
            width = float(width_nm) if width_nm else x1 - x0
            if not width > 0:
                raise ToolError("width_nm must be positive")
            height = width * (y1 - y0) / (x1 - x0) if x1 > x0 else width
            viewer.frame((x_nm - width / 2, x_nm + width / 2),
                         (y_nm - height / 2, y_nm + height / 2))
        (x0, x1), (y0, y1), pixel = viewer.current()
        return {"view": {"x_nm": [round(x0, 1), round(x1, 1)],
                         "y_nm": [round(y0, 1), round(y1, 1)],
                         "pixel_nm": round(pixel, 3)}}

    @tool("Show the user a plugin in SMAPpy: its section in its tab where it is "
          "pinned (the tab brought forward), else its window, filled in with "
          "the settings given -- the rest at their defaults -- and those "
          "outlined, for the user to check and run with its Run.  Runs nothing "
          "and changes no data, so any mode.  When the user asks to open, show "
          "or set up a plugin, this is the call.  To suggest a run the user "
          "makes in the GUI -- after answering a question from a run on a "
          "copy, say -- give reason (and look, check): it is then a proposal "
          "already opened, its card under the Assistant button, and the "
          "user's run carries it out (list_proposals has its result).  Say in "
          "a few words where it is and what to press.  A preset or a choice "
          "is one of the names describe_plugin lists under 'options'.",
          needs="panels",
          path={"type": "string", "description": "the plugin's path"},
          settings={"type": "object",
                    "description": "flat dotted names, as describe_plugin lists them"},
          reason={"type": "string",
                  "description": "a suggestion: why to run it with these settings"},
          look={"type": "string", "description": "a suggestion: what to look at after "
                                                 "the run"},
          check={"type": "string",
                 "description": "a suggestion: a condition on the result's numbers, as "
                                "run_plugin's"})
    def open_plugin(self, path: str, settings: Optional[Dict[str, Any]] = None,
                    reason: str = "", look: str = "", check: str = "") -> Dict[str, Any]:
        cls = self._plugin(path)
        values = self.settings_for(path, settings)
        self._checkable(check)
        ident = None
        if reason or look or check:
            # a suggestion, opened at once: the card says why, the run is the user's
            proposal = Proposal(f"p{next(self._ids)}", "run_plugin",
                                {"path": path, "settings": dict(settings or {}),
                                 "layer": 0, "apply": True}, reason,
                                status="opened", look=look, check=check)
            self.proposals.append(proposal)
            ident = proposal.id
        where = self.panels(path, values, list(settings or {}), ident)
        answer = {"opened": cls.name or path, "settings": settings or {}}
        if isinstance(where, str) and where:
            answer["where"] = where
        if ident is not None:
            answer["proposal"] = ident
        return answer

    @tool("Open one of SMAPpy's own windows that is not a plugin: the ROI "
          "manager (on an ROI, given its number), the 3D view, the batch "
          "window, the PSF calibration, the microscope manager, the "
          "camera editor, the help window.  session_state lists them under "
          "'windows'.  Changes nothing, so it works in suggest mode too.  "
          "What is inside the PSF calibration window -- files, "
          "settings, Detect, Calibrate, Save -- is list_actions' "
          "('PSF calibration'); open_window is not needed first.",
          needs="windows",
          name={"type": "string", "description": "e.g. 'ROI manager', '3D view'"},
          roi={"type": "integer",
               "description": "for the ROI manager: the ROI to show, by its number"})
    def open_window(self, name: str, roi: Optional[int] = None) -> Dict[str, Any]:
        chosen = _pick("name", name, [(n, n) for n in self.windows])
        roi_id = None
        if roi is not None:
            if chosen != "ROI manager":
                raise ToolError("roi is for the ROI manager")
            found = next((r for r in self.session.rois.rois.values()
                          if r.number == roi), None)
            if found is None:
                numbers = sorted(r.number for r in self.session.rois.rois.values())
                raise ToolError(f"no ROI {roi}; there are "
                                f"{', '.join(map(str, numbers)) or 'none'}")
            roi_id = found.id
        self.windows[chosen](roi_id)
        return {"opened": chosen, **({"roi": roi} if roi is not None else {})}

    @tool("What SMAPpy's windows show now, as the user sees them.  Without "
          "name: the tabs with the plugins pinned to each, the open windows "
          "and what is in front.  With a name from that list, or a plugin's "
          "path: a plugin's panel -- its settings by run_plugin's names, those "
          "that differ from the defaults, what its auto fields resolve to, the "
          "fields it does not read now, its notice, status and last run (a "
          "result for figure) -- or a tab or window: each field by its section "
          "and label with its value, choices and whether it is greyed, its "
          "tables, notes and buttons.  Read before answering about what the "
          "user sees ('are my settings right?', 'why is this greyed?', 'which "
          "calibration does the fit use?') and before set_gui; never guess "
          "what a form holds.  Changes nothing.",
          needs="gui",
          name={"type": "string",
                "description": "e.g. 'Localize > Spline 3D', 'Render', 'ROI manager', "
                               "'Localize/Spline 3D'; empty: the list"},
          fields={"type": "array", "items": {"type": "string"},
                  "description": "only the fields whose names start with these "
                                 "(or have them after a '.' or '/'), for a long form"})
    def read_gui(self, name: str = "", fields: Optional[List[str]] = None
                 ) -> Dict[str, Any]:
        if not name.strip():
            return self.gui.overview()
        out = self.gui.read(name, fields)
        result = out.pop("_result", None)
        if result is not None:
            # kept once, while it is the same object: an id may be reused once it is gone
            ident = self._gui_results.get(id(result))
            if ident is None or not any(k.id == ident and k.result is result
                                        for k in self.results):
                ident = self._keep(out.get("plugin", name), True, result).id
                self._gui_results[id(result)] = ident
            out["last_run"] = {"result": ident, "text": (result.text or "")[:1500],
                               "figures": [p.name or "main" for p in result.figures()]}
        return out

    @tool("Set fields of a panel, tab or window the user has open -- by the "
          "names read_gui gives (a plugin's: run_plugin's dotted names) -- "
          "leaving the rest as they are.  Set as typed, so the window answers "
          "as to an edit: a preset fills the rest, other fields grey out.  A "
          "plugin's panel, the Render tab and most windows are set in suggest "
          "mode too: they change a form, run later, or what is shown; the ROI "
          "manager's and the Regions tab's fields change the ROIs, a proposal "
          "there.  Buttons are do_action's.  Answers what was set and the "
          "fields as they read now; say what you changed.",
          needs="gui",
          name={"type": "string", "description": "as read_gui names it"},
          values={"type": "object",
                  "description": "field name: value, e.g. {\"fit.roisize\": 15} or "
                                 "{\"display/LUT\": \"green\"}"},
          reason={"type": "string", "description": "why, for the user (a proposal)"})
    def set_gui(self, name: str, values: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
        if not values:
            raise ToolError("give values: the fields to set, by read_gui's names")
        entry = self.gui.find(name)
        kind = self.gui.changes(entry)
        allowed = {"form": True, "view": self._viewing()}.get(kind, self._changing())
        if not allowed:
            return self._propose("set_gui", {"name": entry.name, "values": values}, reason)
        cls = self.gui.plugin_class(entry.name)
        if cls is not None:
            values = self._named(cls, values)       # a preset or a choice named loosely
        answer = self.gui.write(entry.name, values)
        now = self.gui.read(entry.name, [str(k) for k in values])
        now.pop("_result", None)
        return {**answer, "now": {k: v for k, v in now.items()
                                  if k not in ("name", "kind", "in_front")}}

    @tool("Bring a panel, tab or window forward and, given fields, unfold, "
          "scroll to and outline them for a few seconds: to show the user "
          "where something is set, or to walk them through steps they make "
          "themselves.  Changes no value; any mode.",
          needs="gui",
          name={"type": "string", "description": "as read_gui names it"},
          fields={"type": "array", "items": {"type": "string"},
                  "description": "fields' names, as read_gui gives them"})
    def focus_gui(self, name: str, fields: Optional[List[str]] = None) -> Dict[str, Any]:
        return self.gui.focus(name, fields or [])

    @tool("Write a guide: a larger task (\"analyse this DNA-PAINT measurement\") "
          "as steps the user makes in SMAPpy one by one, with your suggested "
          "values, why, and what to look at -- shown as a list beside the "
          "panels.  SMAPpy runs it without you: Do next opens a step's panel "
          "filled in with the fields outlined, the user runs it there, and its "
          "checks show; a failed one offers to ask you.  For teaching a "
          "workflow, not for one change (that is a proposal).  Changes nothing, "
          "so any mode.  The guide is YAML: title, description, steps; a step "
          "is title and ONE of plugin (with values: run_plugin's dotted names; "
          "leave a setting that follows from the data on auto), action "
          "(do_action's name, with arguments) or window (read_gui's name, to "
          "look at); and why (a sentence or two), look (what to look at "
          "afterwards), good (what a good result looks like), fields (what to "
          "outline; default the values' names), needs (columns it reads that "
          "an earlier step makes) and check (a condition on the result's "
          "numbers in Filter ROIs' syntax, e.g. 'drift_max_nm < 50' -- only "
          "names you saw in a run on a copy).  A step is a unit of meaning, "
          "not one per field.  read_guide says where the user is.",
          needs="guides",
          guide={"type": "string", "description": "the guide's YAML"})
    def write_guide(self, guide: str) -> Dict[str, Any]:
        from .. import guide as guides
        try:
            written = guides.parse(guide)
        except guides.GuideError as error:
            raise ToolError(str(error)) from None
        for number, step in enumerate(written.steps, 1):
            where = f"step {number} ({step.title})"
            try:
                if step.plugin:
                    cls = self._plugin(step.plugin)
                    step.values = self._named(cls, step.values)
                    self.settings_for(step.plugin, step.values)      # refuses an unknown name
                    self._outlinable(cls, step.fields)
                elif step.action:
                    if self.actions is not None:
                        actions = self.actions()
                        step.action = _pick("action", step.action, [(n, n) for n in actions])
                        unknown = sorted(set(step.arguments) - set(actions[step.action].arguments))
                        if unknown:
                            raise ToolError(f"{step.action} has no argument "
                                            f"{', '.join(unknown)}")
                elif self.gui is not None:
                    step.window = self.gui.find(step.window).name
            except ToolError as error:
                raise ToolError(f"{where}: {error}") from None
        replaced = self.guides.current()
        self.guides.show(written)
        answer = {"shown": written.title, "steps": len(written.steps),
                  "note": "The guide is beside the panels; the user makes the steps.  "
                          "read_guide says where they are and what they changed."}
        if replaced is not None and not replaced.finished():
            answer["replaced"] = replaced.title
        return answer

    def _outlinable(self, cls, names: Sequence[str]) -> None:
        """Every name in ``names`` a field or a part of ``cls``'s form."""
        from ..batch import _flat_specs
        known = list(_flat_specs(cls.specs()))
        for name in names:
            if not any(k == name or k.startswith(name + ".") for k in known):
                raise ToolError(f"{cls.name or cls.path} has no field {name!r} to outline; "
                                "describe_plugin lists them")

    @tool("Where the user is in the guide: each step's status (todo, opened, "
          "done, skipped), what they ran it with where it differs from your "
          "suggestion, its checks' outcome -- the condition, the plugin's "
          "warnings and notice -- the columns it added and its result (an id "
          "for figure).  Read it when the user asks about the guide, before "
          "explaining a failed check or a later step that clashes.",
          needs="guides")
    def read_guide(self) -> Dict[str, Any]:
        current = self.guides.current()
        if current is None:
            return {"guide": None, "note": "no guide is shown; write_guide writes one"}
        return current.state()

    @tool("What SMAPpy's menus and buttons do, by name -- File/Open, File/Add "
          "(the Load plugin's buttons), the Render tab's layer buttons, the "
          "tabs, View, Edit, and the controls inside the bead and PSF "
          "calibration windows (each window's State first: a job there runs "
          "in the window and State says when it is done) -- each with what it does and its arguments: "
          "what a click would ask for (a file, a layer) is an argument.  "
          "do_action does one.  A prefix narrows it: 'File', 'Render'.",
          needs="actions",
          prefix={"type": "string", "description": "the start of a name"})
    def list_actions(self, prefix: str = "") -> List[Dict[str, Any]]:
        low = prefix.strip().lower()
        return [action.as_dict() for name, action in self.actions().items()
                if name.lower().startswith(low)]

    @tool("Do what a menu item or a button of SMAPpy does, by its name in "
          "list_actions, with its arguments -- as the user would click it, "
          "but asking nothing.  One that changes only what is shown is made "
          "in suggest mode too; any other is a proposal there.",
          needs="actions",
          name={"type": "string", "description": "e.g. 'File/Add'"},
          arguments={"type": "object", "description": "as list_actions gives them"},
          reason={"type": "string", "description": "why, for the user (a proposal)"})
    def do_action(self, name: str, arguments: Optional[Dict[str, Any]] = None,
                  reason: str = "") -> Dict[str, Any]:
        actions = self.actions()
        chosen = actions[_pick("name", name, [(n, n) for n in actions])]
        arguments = dict(arguments or {})
        unknown = sorted(set(arguments) - set(chosen.arguments))
        if unknown:
            raise ToolError(f"{chosen.name} has no argument {', '.join(unknown)}; it "
                            f"takes {', '.join(chosen.arguments) or 'none'}")
        missing = [a for a in chosen.required if a not in arguments]
        if missing:
            raise ToolError(f"{chosen.name} needs {', '.join(missing)}")
        if not (self._viewing() if chosen.shows else self._changing()):
            return self._propose("do_action", {"name": chosen.name,
                                               "arguments": arguments}, reason)
        try:
            answer = chosen.run(**arguments)
        except ToolError:
            raise
        except Exception as error:
            raise ToolError(f"{chosen.name} failed: {type(error).__name__}: {error}") from None
        return {"done": chosen.name, **({"answer": _plain(answer)} if answer else {})}

    @tool("Undo the last changes to the table.",
          steps={"type": "integer", "description": "how many, default 1"},
          reason={"type": "string", "description": "why, for the user (a proposal)"})
    def undo(self, steps: int = 1, reason: str = "") -> Dict[str, Any]:
        if not self.session.can_undo:
            raise ToolError("nothing to undo")
        if not self._changing():
            return self._propose("undo", {"steps": steps}, reason)
        self.session.undo(steps)
        return {"undo": self.session.undo_labels()[-5:]}

    @tool("Save the session's localizations (HDF5) as a new file, where the user "
          "asks (else under the output folder).  A file already there is replaced "
          "only if the user says so in SMAPpy's dialog; otherwise it is kept and "
          "the save takes the next free name.",
          path={"type": "string", "description": "relative to the output folder, "
                                                 "or absolute"},
          reason={"type": "string", "description": "why, for the user (a proposal)"})
    def save(self, path: str, reason: str = "") -> Dict[str, Any]:
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = self.output / target
        why = self._allowed(target)
        if why:
            raise ToolError(why)
        if target.resolve() in self._data_files({}, {}):
            raise ToolError(f"{target} is open in the session: File > Save writes over it; "
                            "the assistant writes a new file")
        if not self._changing():
            return self._propose("save", {"path": path}, reason)
        if target.is_file() and target.resolve() not in self._wrote:
            answer = "keep" if self.ask_overwrite is None else self.ask_overwrite([target])
            if answer in (None, "cancel"):
                raise ToolError(f"not saved: the user cancelled -- {target} exists")
            if answer == "keep":
                from ..overwrite import free_name
                target = free_name(target)
        self._will_write([target])
        written = self.session.save(target)
        return {"saved": str(written or target)}

    @tool("Save a chain where SMAPpy finds it: it appears in the plugin tree "
          "under its path, in the GUI and to smappy-batch.  Only when the "
          "user asked for the workflow to be kept.",
          chain={"type": "string", "description": "the chain's text"},
          name={"type": "string", "description": "its file name, without .chain.yaml"},
          reason={"type": "string", "description": "why, for the user (a proposal)"})
    def save_chain(self, chain: str, name: str, reason: str = "") -> Dict[str, Any]:
        from ..batch import validate_chain
        from ..chain import write
        from .. import plugins
        spec = self._chain(chain)
        _, problems = validate_chain(spec)
        errors = [str(p) for p in problems if p.level == "error"]
        if errors:
            raise ToolError("the chain does not validate:\n" + "\n".join(errors))
        if not self._changing():
            return self._propose("save_chain", {"chain": chain, "name": name}, reason)
        stem = knowledge._slug(name)
        target = plugins.chains_dir() / f"{stem}.chain.yaml"
        if target.exists():
            raise ToolError(f"{target} exists; choose another name")
        target.parent.mkdir(parents=True, exist_ok=True)
        write(spec, target)
        plugins.discover(force=True)
        return {"saved": str(target)}

    # ---------------------------------------------------------------- knowledge
    @tool("Keep a note in the user's local knowledge base: a decision, an "
          "answer, a value, how a problem was solved.  ONLY after the user "
          "has said, in this conversation, that this should be kept -- ask "
          "first, quoting what you would write.",
          title={"type": "string"}, text={"type": "string", "description": "Markdown"},
          tags={"type": "array", "items": {"type": "string"}})
    def remember(self, title: str, text: str, tags: Sequence[str] = ()) -> Dict[str, Any]:
        path = knowledge.remember(self.knowledge, title, text, tags)
        return {"kept": path.stem, "file": str(path)}

    @tool("Search the user's knowledge base: what earlier sessions were asked "
          "to keep.  Without a query, the newest notes.  Look here before "
          "deciding something the user may have decided already.",
          query={"type": "string"}, limit={"type": "integer", "description": "default 20"})
    def recall(self, query: str = "", limit: int = 20) -> List[Dict[str, Any]]:
        return knowledge.recall(self.knowledge, query, limit)

    @tool("Delete a note from the knowledge base, when the user asks.",
          name={"type": "string", "description": "the note's name, from recall"})
    def forget(self, name: str) -> Dict[str, Any]:
        gone = knowledge.forget(self.knowledge, name)
        if gone is None:
            raise ToolError(f"no note {name!r}")
        return {"forgotten": gone.stem}

    @tool("Note a tool SMAPpy lacks, for its developers.  When you had to take a "
          "detour because no tool does what the user asked directly, say so in "
          "one sentence after helping and ask whether to note it; call this "
          "ONLY after the user said yes.",
          asked={"type": "string", "description": "what the user wanted, in their words"},
          workaround={"type": "string", "description": "how you got there instead"},
          tool={"type": "string",
                "description": "the tool that would have done it, in a line"})
    def note_missing_tool(self, asked: str, workaround: str, tool: str) -> Dict[str, Any]:
        path = knowledge.note_missing_tool(self.missing_tools, asked, workaround, tool)
        return {"noted": tool, "file": str(path)}

    @tool("Record a step you computed with code of your own instead of a "
          "plugin -- an analysis, a fit, a statistic, a figure from the data.  "
          "Plumbing, a plot or a statistic needs no asking; a new algorithm, "
          "fit or correction is written only after the user agreed to it.  "
          "Recording it keeps the analysis honest: "
          "it goes into the session's history beside the plugins' runs, where "
          "the user sees it, and into a log of steps no plugin made.  Call it "
          "once per such step, without asking; not for scratch work you threw "
          "away, and not for a run_plugin or run_chain, which are recorded.",
          what={"type": "string",
                "description": "what the code computed, in a line"},
          why={"type": "string",
               "description": "why no plugin did it: none does it, or what the "
                              "nearest plugin lacks"},
          used={"type": "array", "items": {"type": "string"},
                "description": "the plugins' paths whose results it built on"},
          script={"type": "string",
                  "description": "the script's file, if there is one: copied "
                                 "beside the log"})
    def record_own_code(self, what: str, why: str, used: Sequence[str] = (),
                        script: str = "") -> Dict[str, Any]:
        if not what.strip() or not why.strip():
            raise ToolError("record_own_code needs what the code computed and "
                            "why no plugin did it")
        known = set(_plugin_paths())
        unknown = [u for u in used if u not in known]
        if unknown:
            raise ToolError(f"no plugin {', '.join(map(repr, unknown))}: give the "
                            "paths list_plugins shows")
        kept = knowledge.record_own_code(self.own_code, what, why, list(used),
                                         Path(script) if script else None)
        self.session.log("own code", f"{what.strip()} (no plugin: {why.strip()})",
                         used=list(used), **({"script": script} if script else {}))
        out = {"recorded": what.strip(), "file": str(kept["file"]),
               "history": "in the session's history as 'own code'"}
        if kept["copy"] is not None:
            out["copy"] = str(kept["copy"])
        if kept["note"]:
            out["script"] = kept["note"]
        return out

    @tool("What was proposed in suggest mode, and what the user did with "
          "each: its status is proposed, opened (its panel shown to the user, "
          "filled in), done or dismissed.  A run the user made from the panel "
          "has its result's id (for figure) and the settings it ran with, "
          "which the user may have changed.")
    def list_proposals(self) -> List[Dict[str, Any]]:
        return [p.as_dict() for p in self.proposals]


def _column_values(v: np.ndarray, bins: int, span=None, name: str = ""):
    """One column's statistics and histogram, for read_values: ``(entry,
    (counts, edges))``.  An integer column with few distinct values -- frames
    of a short movie, a channel -- gets a bin per value, so a count is a
    count of that value and not of a bin straddling two.  In an id column
    (``name``, `ids.is_id`) ``n_unique`` counts the ids, not -1 ("in none"),
    and ``n_none`` the rows in none."""
    entry: Dict[str, Any] = {"n": int(v.size)}
    numeric = np.issubdtype(v.dtype, np.number) or v.dtype == bool
    if not numeric:
        distinct, counts = np.unique(v.astype(str), return_counts=True)
        entry["n_unique"] = int(distinct.size)
        entry["counts"] = {str(d): int(c) for d, c in zip(distinct[:50], counts[:50])}
        return entry, None
    v = v.astype(float)
    finite = v[np.isfinite(v)]
    if finite.size < v.size:
        entry["n_not_finite"] = int(v.size - finite.size)
    if not finite.size:
        return entry, None
    distinct = np.unique(finite)
    entry["n_unique"] = int(distinct.size)
    from ..ids import is_id
    if name and is_id(name):
        entry["n_unique"] = int((distinct >= 0).sum())
        entry["n_none"] = int((finite < 0).sum())
    entry.update({k: round(float(f(finite)), 6) for k, f in (
        ("min", np.min), ("max", np.max), ("mean", np.mean),
        ("median", np.median), ("std", np.std))})
    lo, hi = (float(span[0]), float(span[1])) if span else (entry["min"], entry["max"])
    integer = bool(np.all(distinct == np.round(distinct)))
    if integer and hi - lo + 1 <= max(bins, 1) * 4 and hi - lo + 1 <= 2000:
        edges = np.arange(np.floor(lo), np.floor(hi) + 2) - 0.5
    else:
        edges = np.linspace(lo, hi if hi > lo else lo + 1, bins + 1)
    counts, edges = np.histogram(finite, bins=edges)
    entry["histogram"] = {"counts": counts.tolist(),
                          "edges": [round(float(e), 6) for e in edges]}
    return entry, (counts, edges)


def _histograms_png(drawn, what: str) -> bytes:
    """The histograms of read_values, one panel each, as a PNG."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    shown = [(c, h) for c, h in drawn if h is not None]
    if not shown:
        raise ToolError("nothing to draw: no finite numbers in these columns")
    figure = Figure(figsize=(4.5 * len(shown), 3.2))
    FigureCanvasAgg(figure)
    for i, (column, (counts, edges)) in enumerate(shown):
        ax = figure.add_subplot(1, len(shown), i + 1)
        ax.stairs(counts, edges, fill=True)
        ax.set_xlabel(column)
        ax.set_ylabel("count")
    figure.suptitle(what, fontsize=9)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=FIGURE_DPI)
    return buffer.getvalue()


# What a client is told when it connects (MCP's `instructions`): how to work
# with these tools.  Agent-neutral and short: Claude Code keeps only the first
# `INSTRUCTIONS_LIMIT` characters of a server's instructions, and with
# `source_note` and the GUI's note after this it had lost the end of the last
# bullet, where the code is and the whole GUI note (2026-11).  What a single
# tool needs is said in that tool's description; the pages hold the rest.
INSTRUCTIONS_LIMIT = 4096
INSTRUCTIONS = """\
SMAPpy analyses single-molecule localization microscopy data.  These tools
work on one open session.

* Help as the user asks: explain how to do it in SMAPpy (the plugin, its
  settings, what the numbers mean), suggest it, or do it (act mode).  When
  unclear, explain and offer to suggest.  In suggest mode changes become
  proposals: explain each.
* session_state first.  list_plugins once: every plugin, its options.
* To find the plugin for a question, find_plugins with several phrasings
  (its description says how), then read_doc of every plausible hit and
  judge it against the question and the data: a plugin whose needs the
  data does not meet is not usable.  Say which you chose and why not a
  close alternative; if none fits, say so.  read_source when a page leaves
  a question open: the code is the authority.
* Try with run_plugin (apply=false, the default) and judge the numbers and
  figures against the page before applying.  Unsure a method suits the
  data: check it on simulated data with a known truth (File/Simulate).
* Plugins first: what a plugin or SMAPpy's functions (find_functions)
  compute, use; never rewrite it.  Plumbing between plugins, a plot or a
  summary statistic needs no asking.  More -- a new algorithm, fit or
  correction, a plugin of the user's -- propose first, in either mode:
  what it would compute and why no plugin does; write it only on a yes.
  record_own_code each step of your code that went into a result.
* Say what you did in two parts: what SMAPpy's plugins did (as a chain
  where it can be one: validate_chain, run_chain) and what your own code
  did.  Offer to make code worth keeping a plugin of the user's.
* A task to learn step by step: write_guide, its steps tried on a copy.
* "In the ROI" means the one ROI drawn in the 2D view (set_roi), which
  every plugin run on a layer is cut to -- not the ROI manager's many,
  unless the user names one by its number.
* recall before deciding what the user may have decided; remember,
  save_chain and note_missing_tool only on the user's yes.
* Without file and shell tools (a chat client), when a task needs them,
  say once that Claude Code can do it (Assistant > Start assistant).
"""
