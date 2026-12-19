"""The assistant in the GUI: a button, the proposals, the settings, the start.

The assistant runs in the user's own client (`docs/ai-integration.md`); what
is here is SMAPpy's side of it, shaped by what is looked at how often:

* **Every moment**: whether an assistant is connected, whether it may act
  or only suggest, and what it proposed.  That is one button in the render
  window's toolbar (`AssistantButton`, where one's eyes are), and under it
  the list of proposals (`ProposalList`), dropped down inside the window
  over the picture's corner (`ProposalOverlay`).  It opens by itself when
  something arrives, stays until it is collapsed -- the button still says
  what waits -- and collapses by itself when the last proposal is dealt
  with.  Inside the window rather than a window of its own: it moves with
  the picture, never takes the focus from the terminal one types in, and
  cannot get lost behind it.  The mode is in sight there: it decides what
  the assistant may do to the data.
* **Once**: which client to start and where, the folder it may write into,
  the mode to start in, whether to listen from the start.  That is the
  settings window (`AssistantSettings`), behind *settings...*, kept in the
  configuration (`preferences`).

A proposal to run a plugin or a chain is never run from here: *Open* shows
the plugin's panel filled in -- its section where it is pinned, else its
window -- with the settings the assistant set outlined (`PluginPanel.take_settings`,
`guide_panel.open_in_panel`), the user runs it with its Run, and that run
carries the proposal out (`AssistantServer.watch`): it is done, and the
assistant can read its result.  The rest -- open a file, undo, save -- is
one click, *Do it*.

**A proposal is a guide's step of one** (`smappy.guide`, `Proposal.step`):
the card is written as a guide's step is (`guide_panel.step_html`) -- why,
the values (the first few), what to look at -- and after the user's run
its checks show, the plugin's warnings and notice and the assistant's
condition on the numbers.  One whose checks are troubled stays on the list
until dismissed, with *Ask the assistant*; one that ran cleanly goes.  What
a proposal does not borrow: a list of steps, progress, *Save as chain* --
it often arrives unasked, from suggest mode, and is no lesson.
"""
from __future__ import annotations

import json
import os
import traceback
from pathlib import Path
from typing import Callable, Dict, Optional

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton,
                               QRadioButton, QToolButton,
                               QVBoxLayout, QWidget)

from .widgets import note_style

TERMINAL_WIDTH = 480    # wide enough for a client's replies, which wrap; narrow enough to sit beside
TERMINAL_MIN = 360      # narrower than this, it goes over the picture's right edge instead


def terminal_column(beside: Optional[QRect], screen: QRect, width: int = TERMINAL_WIDTH,
                    minimum: int = TERMINAL_MIN):
    """The assistant's terminal beside the picture ``beside`` (its frame),
    (left, top, right, bottom): against its right edge, as tall, narrowed
    down to ``minimum`` where the screen ends sooner; with less room than
    that, at the screen's right edge over the picture.  Never past the
    screen: a window with its title bar off it cannot be moved by hand."""
    right_edge = screen.right() + 1
    width = min(width, screen.width())
    if beside is None:
        return (right_edge - width, screen.top(), right_edge, screen.bottom() + 1)
    top = max(beside.top(), screen.top())
    bottom = min(beside.bottom() + 1, screen.bottom() + 1)
    left = beside.right() + 1
    if right_edge - left >= minimum:
        width = min(width, right_edge - left)
    else:
        left = right_edge - width
    left = max(left, screen.left())
    return (left, top, left + width, bottom)

OPENS = ("run_plugin", "run_chain")      # proposals shown in a panel, not done here
NEW_STYLE = "font-weight: bold; color: #c06000;"

DEFAULTS = {"client": "", "command": "", "folder": "", "output": "",
            "mode": "suggest", "allow_at_start": False, "pre_allow": True,
            "show_runs": True, "close_terminal": True}


def preferences() -> Dict:
    from .. import config
    saved = config.get("assistant") or {}
    return {**DEFAULTS, **(saved if isinstance(saved, dict) else {})}


def working_folder() -> Path:
    """The folder the assistant works in: the one chosen in *Start assistant*
    (the preference ``folder``), else `launch.default_folder`.  Read each
    time, so the server follows a folder chosen later."""
    from ..assistant import launch
    folder = preferences()["folder"]
    return Path(folder).expanduser() if folder else launch.default_folder()


def save_preferences(values: Dict) -> None:
    from .. import config
    config.set("assistant", {**preferences(), **values})


def _default_folder() -> Path:
    from ..assistant.launch import default_folder
    return default_folder()


def _name_of(path) -> str:
    """A plugin as the menus name it ("RCC drift correction"), not its path."""
    from .. import plugins
    try:
        ref = plugins.refs().get(path)
    except Exception:
        ref = None
    return (ref.name if ref is not None and ref.name else None) or str(path)


def _is_table(path) -> bool:
    """A localization table, for the window's own loader; an image goes
    through the tool, which opens it as sources."""
    from .drops import LOCS, kind_of
    return kind_of(path) == LOCS


def _file_name(path) -> str:
    """A file as a proposal's heading names it: its name alone -- a whole path
    has nowhere to wrap and was cut off at the overlay's edge; the card's
    tooltip has it whole (`full_paths`)."""
    return Path(str(path)).name or str(path)


def full_paths(proposal) -> str:
    """The files a proposal names, whole: the heading's tooltip."""
    a = proposal.arguments
    return "\n".join(str(a[k]) for k in ("path",) if a.get(k)
                     and proposal.tool in ("load", "save"))


def describe(proposal) -> str:
    """A proposal in a line, as the user reads it."""
    a = proposal.arguments
    if proposal.tool == "run_plugin":
        # the values are the card's, under it (`step_html`): a line of them
        # all ran off the overlay's edge
        layer = f" on layer {a['layer']}" if a.get("layer") else ""
        return f"Run {_name_of(a.get('path'))}{layer}"
    if proposal.tool == "run_chain":
        return "Run a chain of plugins"
    if proposal.tool == "load":
        return ("Add " if a.get("append") else "Open ") + _file_name(a.get("path"))
    if proposal.tool == "undo":
        n = a.get("steps", 1)
        return f"Undo {n} step{'s' if n != 1 else ''}"
    if proposal.tool == "save":
        return f"Save the localizations as {_file_name(a.get('path'))}"
    if proposal.tool == "save_chain":
        return f"Keep the chain as {a.get('name')!r}"
    if proposal.tool == "set_filter":
        return (f"Remove the filter on {a.get('column')}" if a.get("remove") else
                f"Filter {a.get('column')} to {a.get('lo')} .. {a.get('hi')}")
    if proposal.tool == "set_grouped":
        return f"Show layer {a.get('layer', 0)} {'grouped' if a.get('on') else 'ungrouped'}"
    if proposal.tool == "do_action":
        given = ", ".join(f"{k} = {v}" for k, v in (a.get("arguments") or {}).items())
        return f"{a.get('name')}" + (f": {given}" if given else "")
    if proposal.tool == "set_layer":
        shown = ", ".join(f"{k} = {v}" for k, v in a.items() if k != "layer")
        return f"Layer {a.get('layer', 0)}: {shown}"
    return f"{proposal.tool}({a})"


class AssistantControls(QObject):
    """What the button, the list and the settings act through: the server,
    the session's windows, and starting a client.  One per control window."""

    changed = Signal()          # the server's, and a proposal opened or seen

    def __init__(self, session, server=None, parent=None,
                 open_plugin: Optional[Callable] = None,
                 load: Optional[Callable] = None,
                 beside: Optional[QWidget] = None):
        super().__init__(parent)
        prefs = preferences()
        if server is None:
            from .assistant_server import AssistantServer
            server = AssistantServer(session, parent=self)
        server.assistant.mode = prefs["mode"]
        if prefs["output"]:
            server.set_output(prefs["output"])
        self.session = session
        self.server = server
        # the main window's own plugin windows and loader when there is one,
        # so a plugin opened here is the one the Plugins menu opens
        self.open_plugin = open_plugin or self._own_window
        self.load = load
        self.beside = beside                # the render window, for placing
        # the assistant's open_plugin: a plugin's window, filled in
        server.assistant.panels = self.show_plugin
        # a pinned plugin's panel, shown in its tab: the main window's
        # (`ControlWindow._assistant_panel`); without one, its window
        self.find_panel: Optional[Callable] = None
        # where a loaded workspace had the terminal, (left, top, right,
        # bottom), else None: the main window's (`ControlWindow.saved_terminal`)
        self.saved_bounds: Optional[Callable] = None
        self.show_runs(prefs["show_runs"])
        self._windows: Dict[str, QWidget] = {}
        self.settings_window: Optional[QWidget] = None
        # shows the list of proposals: the toolbar button's overlay
        # (`AssistantButton.attach`); nothing without one
        self.reveal: Callable[[], None] = lambda: None
        self.message = ""                   # the last thing said to the user
        # after Start found the old terminal: did it come back?
        self._reconnect_check = QTimer(self)
        self._reconnect_check.setSingleShot(True)
        self._reconnect_check.setInterval(6000)
        self._reconnect_check.timeout.connect(self._check_reconnected)
        server.changed.connect(self._server_changed)
        # the assistant's guide, beside the panels (`gui.guide_panel`)
        from .guide_panel import GuideControls
        self.guides = GuideControls(self, self)
        server.assistant.guides = self.guides
        self._about_connecting = False      # `message` says a client is awaited

    # ---------------------------------------------------------------- state
    def live(self):
        """The proposals on the list: those waiting, and those done whose
        checks the user should see -- a failed condition, a warning -- until
        dismissed."""
        return [p for p in self.server.assistant.proposals
                if p.status in ("proposed", "opened")
                or (p.status == "done" and not p.seen and _troubled(p))]

    def client_label(self) -> str:
        names = self.server.client_names()
        if names:
            return names[0].split(" ")[0]
        from ..assistant.launch import CLIENTS
        chosen = CLIENTS.get(preferences()["client"])
        return "" if chosen is None else chosen.label.split(" ")[0]

    def _server_changed(self) -> None:
        try:
            if self._about_connecting and self.server.clients:
                # it came: what was said while waiting for it is not true now
                self._about_connecting = False
                self.message = ""
        except Exception:
            traceback.print_exc()
        self.changed.emit()

    def say(self, text: str) -> None:
        self.message = text
        self.changed.emit()

    # -------------------------------------------------------------- actions
    def set_mode(self, mode: str) -> None:
        self.server.set_mode(mode)

    def allow(self, on: bool) -> bool:
        if not on:
            self.server.stop()
            return True
        ok = self.server.start()
        if not ok:
            self.say(f"could not listen: {self.server.error}")
        return ok

    def start(self) -> None:
        """*Start assistant*: listen, start the chosen client and place it
        beside the picture.  The first time, one question."""
        from .. import config
        from ..assistant import launch
        prefs = preferences()
        if prefs["client"] not in launch.CLIENTS:
            self.ask_which()                # the first time: one question
            return
        if self.server.listening and self.server.clients:
            # one assistant at a time: two share one list and one switch, and
            # in act mode would change the table without knowing of each other
            raised = launch.raise_terminal()
            self.show_proposals()
            names = ", ".join(self.server.client_names())
            self.say(f"{names} is connected already" + ("" if raised else
                     ": switch to its window.  To start another, stop this one first."))
            return
        if not self.allow(True):
            return
        # a folder of its own, the same each time; the data's beside it
        # (`launch`, "It works in a folder of its own")
        folder = working_folder()
        client = launch.CLIENTS[prefs["client"]]
        if prefs["client"] == "manual":
            # SMAPpy listens; the user starts theirs with what the settings copy
            self.show_proposals()
            self.say("Listening.  Start your assistant with the command (or the "
                     "JSON) the settings copy.")
            return
        if prefs["client"] == "claude-app" and not self._may_write_project(folder):
            return
        settings = config.config_dir() / "assistant"
        running = client.terminal and launch.terminal_running(settings)
        if running:
            # one assistant for all the windows: the one running -- in another
            # window, or waiting since its window quit -- comes here, with its
            # conversation, and is told so (`attach`, "One assistant")
            self.server.call_assistant_here()
            launch.raise_terminal()
        if running or (client.terminal and launch.raise_terminal()):
            # (a terminal of a SMAPpy before this version, found on a Mac by
            # its window: it reconnects by itself once this listens)
            self.show_proposals()
            self.say("Your assistant is open already: it comes to this window in a moment.")
            self._about_connecting = True
            self._reconnect_check.start()
            return
        terminal = self._column()
        try:
            line = launch.start(prefs["client"], folder, settings, os.getpid(),
                                own=prefs["command"], pre_allow=prefs["pre_allow"],
                                bounds=terminal, also=[self.server.assistant.output])
        except Exception as error:
            self.say(f"could not start {client.label}: {error}")
            self.show_settings()
            return
        self.show_proposals()
        self.say(line)

    def _check_reconnected(self) -> None:
        try:
            if not self.server.clients:
                self._about_connecting = True     # cleared if it comes late
                self.say("Your assistant has not come yet: it finishes what it is "
                         "doing first.  If it does not come, type /mcp in it and "
                         "reconnect smappy-gui, or close it and press Start "
                         "assistant again.")
        except Exception:
            traceback.print_exc()

    def _may_write_project(self, folder: Path) -> bool:
        from ..assistant.launch import NAME
        target = folder / ".mcp.json"
        current = {}
        try:
            current = json.loads(target.read_text(encoding="utf-8")).get("mcpServers", {})
        except (OSError, ValueError, AttributeError):
            pass
        if NAME in current:
            return True
        answer = QMessageBox.question(
            self.settings_window or self.beside,
            "Assistant",
            f"The Claude app finds the connection to SMAPpy in a file in the "
            f"folder its session works in.  Add '{NAME}' to\n{target}?")
        return answer == QMessageBox.Yes

    def _column(self):
        """Where the terminal goes, as AppleScript takes it, (left, top,
        right, bottom): where the loaded workspace had it, if that is on a
        screen, else beside the picture (`terminal_column`)."""
        saved = self.saved_bounds() if self.saved_bounds is not None else None
        if saved is not None and QApplication.screenAt(QPoint(saved[0], saved[1])) is not None:
            return tuple(saved)
        window = self.beside
        screen = (window.screen() if window is not None else
                  QApplication.primaryScreen()).availableGeometry()
        return terminal_column(window.frameGeometry() if window is not None else None, screen)

    def show_proposals(self) -> None:
        """The list of proposals, dropped down under the toolbar's button."""
        self.reveal()

    def ask_which(self) -> QWidget:
        """The first *Start assistant*: which assistant, and Start."""
        self.chooser = FirstStart(self, self.beside)
        self.chooser.show()
        self.chooser.raise_()
        return self.chooser

    def show_settings(self) -> QWidget:
        if self.settings_window is None:
            self.settings_window = AssistantSettings(self.session, self)
        self.settings_window.show()
        self.settings_window.raise_()
        return self.settings_window

    def show_runs(self, on: bool) -> None:
        """Whether the assistant's applied runs go through the plugins' own
        panels, to be watched, or straight to the session, a little faster."""
        self.server.assistant.runner = self.run_in_panel if on else None

    def run_in_panel(self, path: str, cls, settings):
        """An applied run as the user makes it: the plugin's section shown in
        its tab, or its window; the settings in its form; its Run pressed.
        A `Later` of the result, when the panel says the run ended."""
        from .. import plugins
        from ..assistant.tools import Later, ToolError
        panel = self.find_panel(path) if (self.find_panel is not None and path) else None
        if panel is None:
            known = bool(path) and path in plugins.refs()
            window = self.open_plugin(path) if known else self._own_window(path or "chain", cls)
            panel = getattr(window, "panel", None)
        if panel is None or not hasattr(panel, "run_asked"):
            return None                     # the session's own run, then
        if panel.busy:
            raise ToolError(f"{cls.name or path} is still running in its panel; wait "
                            "for it or ask the user to stop it")
        panel.take_settings(settings)
        later = Later()

        def ended(kind: str, payload) -> None:
            try:
                if panel.job != "run":
                    return                  # a preview the user made meanwhile
                panel.ended.disconnect(ended)
                if kind == "done":
                    later.resolve(payload)
                elif kind == "stopped":
                    later.fail(f"stopped in SMAPpy{': ' + str(payload) if payload else ''}")
                else:
                    lines = str(payload).strip().splitlines()
                    later.fail(f"failed: {lines[-1] if lines else 'see its panel'}")
            except Exception:
                traceback.print_exc()
        panel.ended.connect(ended)
        if not panel.run_asked():
            panel.ended.disconnect(ended)
            later.fail(f"did not start: {panel.status.text() or 'see its panel'}")
        return later

    def show_plugin(self, path: str, settings=None, fields=(), ident=None) -> str:
        """The assistant's `open_plugin`: the plugin's panel where the user would
        work -- its section in its tab where it is pinned, else its window --
        filled in, ``fields`` outlined; nothing run.  With ``ident``, a
        proposal opened at once, whose run the panel's next one is.  Says
        where, for the assistant to tell the user."""
        from .guide_panel import open_in_panel
        panel, said = open_in_panel(self, path, settings, fields)
        if ident is not None:
            self.server.watch(panel, ident)
            self.reveal()
        if said:
            self.say(said)
        self.changed.emit()
        return where_is(panel)

    def open_proposal(self, ident: str) -> Optional[QWidget]:
        """The proposal's plugin in its window, filled in; nothing run.  Its
        next run carries the proposal out."""
        from ..assistant.tools import ToolError
        assistant = self.server.assistant
        proposal = assistant.proposal(ident)
        from .guide_panel import open_in_panel
        said = ""
        try:
            if proposal.tool == "run_chain":
                from ..chain import chain_class
                cls = chain_class(assistant._chain(proposal.arguments["chain"]))
                panel = getattr(self._own_window(cls.path or "chain", cls), "panel", None)
            else:
                path = proposal.arguments["path"]
                settings = assistant.settings_for(path, proposal.arguments.get("settings"))
                panel, said = open_in_panel(self, path, settings,
                                            proposal.step().outlined())
        except (ToolError, RuntimeError) as error:
            self.say(f"could not open it: {error}")
            return None
        if panel is None:
            return None
        self.server.watch(panel, ident)
        proposal.status = "opened"
        if said:
            self.say(said)
        self.changed.emit()
        return panel

    def do_proposal(self, ident: str) -> None:
        proposal = self.server.assistant.proposal(ident)
        try:
            if (proposal.tool == "load" and self.load is not None
                    and _is_table(proposal.arguments["path"])):
                # the window's own loader: in the background, the view reset
                self.load([proposal.arguments["path"]], bool(proposal.arguments.get("append")))
                proposal.status = "done"
            else:
                self.server.assistant.carry_out(ident)
        except Exception as error:
            self.say(f"{proposal.tool} failed: {error}")
        self.changed.emit()

    def dismiss(self, ident: str) -> None:
        proposal = self.server.assistant.proposal(ident)
        if proposal.status == "done":
            proposal.seen = True        # its checks seen: done it stays
        else:
            proposal.status = "dismissed"
        self.changed.emit()

    def ask(self, ident: str) -> str:
        """*Ask the assistant* about a done proposal whose checks are troubled."""
        from .guide_panel import ask_assistant
        proposal = self.server.assistant.proposal(ident)
        outcome = proposal.outcome or {}
        lines = [f"Your proposal {ident} ({describe(proposal)}) did not come out "
                 "as expected."]
        if outcome.get("passed") is False:
            lines.append(f"Its check: {outcome.get('said')}.")
        if outcome.get("warnings"):
            lines.append("It warned: " + "; ".join(outcome["warnings"]))
        lines.append("Please look at it (list_proposals, figure) and help me.")
        text = "  ".join(lines)
        self.say(ask_assistant(text))
        return text

    def _own_window(self, path: str, cls=None):
        """A plugin window kept here, when there is no main window's."""
        from .. import plugins
        from .plugin_panel import PluginWindow
        window = self._windows.get(path)
        if window is not None and cls is not None:
            window.close()                  # a chain is a new class each time
            window.deleteLater()
            window = None
        if window is None:
            window = PluginWindow(cls or plugins.get(path), self.session)
            self._windows[path] = window
        window.show()
        return window


def where_is(panel) -> str:
    """Where a panel is, as the assistant tells the user: its tab, or its window."""
    from .plugin_panel import PluginWindow
    window = panel.window()
    if isinstance(window, PluginWindow):
        return "its own window"
    tabs = getattr(window, "tabs", None)
    if tabs is not None and tabs.currentIndex() >= 0:
        return f"the {tabs.tabText(tabs.currentIndex()).replace('&', '')} tab"
    return ""


def _troubled(proposal) -> bool:
    outcome = proposal.outcome or {}
    return outcome.get("passed") is False or bool(outcome.get("warnings"))


class ProposalList(QWidget):
    """The everyday part: what is connected and running, the proposals, the
    switch.  Dropped down under the toolbar's button (`ProposalOverlay`).

    One proposal at a time, its reason written out under it, ``‹ 2 / 4 ›``
    to step through the others: the panel sits over the picture, and a list
    that grew with the proposals hid either the picture or, in a scroll
    area sized to one row, all but the first.  A new proposal is shown as it
    arrives; one dealt with gives its place to the next.
    """

    def __init__(self, controls: AssistantControls, parent=None):
        super().__init__(parent)
        self.controls = controls
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        self.state = QLabel("")
        self.state.setWordWrap(True)
        self.state.setStyleSheet(note_style())
        column.addWidget(self.state)

        self.empty = QLabel("No proposals.  In suggest mode what the assistant would "
                            "change waits here.")
        self.empty.setWordWrap(True)
        self.empty.setStyleSheet(note_style())
        column.addWidget(self.empty)
        # the proposal shown: what, why, and what to do with it
        self.card = QWidget()
        card = QVBoxLayout(self.card)
        card.setContentsMargins(0, 0, 0, 0)
        self.text = QLabel("")
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        # the step written out: why, the values, what to look at, the checks
        self.why = QLabel("")
        self.why.setWordWrap(True)
        self.why.setTextFormat(Qt.RichText)
        self.why.setTextInteractionFlags(Qt.TextSelectableByMouse)
        card.addWidget(self.text)
        card.addWidget(self.why)
        actions = QHBoxLayout()
        self.previous = QToolButton(text="\u2039", autoRaise=True)
        self.previous.setToolTip("the proposal before")
        self.previous.clicked.connect(lambda: self._step(-1))
        self.page = QLabel("")
        self.page.setStyleSheet(note_style())
        self.next = QToolButton(text="\u203a", autoRaise=True)
        self.next.setToolTip("the next proposal")
        self.next.clicked.connect(lambda: self._step(1))
        for widget in (self.previous, self.page, self.next):
            actions.addWidget(widget)
        actions.addStretch(1)
        self.go = QPushButton("Open")
        self.go.clicked.connect(self._go)
        self.ask = QPushButton("Ask the assistant")
        self.ask.setToolTip("put a question about this on the clipboard and bring the "
                            "assistant's window forward")
        self.ask.clicked.connect(self._ask)
        self.dismiss = QToolButton(text="\u00d7")
        self.dismiss.setToolTip("dismiss: off the list; the assistant can see you did")
        self.dismiss.clicked.connect(self._dismiss)
        actions.addWidget(self.ask)
        actions.addWidget(self.go)
        actions.addWidget(self.dismiss)
        card.addLayout(actions)
        column.addWidget(self.card)
        column.addStretch(1)

        footer = QHBoxLayout()
        self.suggest = QRadioButton("suggest")
        self.suggest.setToolTip("read, try on copies and propose; a change waits here. "
                                "Filters, grouping and the view it changes at once")
        self.act = QRadioButton("act")
        self.act.setToolTip("change the session itself: run plugins, open and save "
                            "files under the output folder")
        group = QButtonGroup(self)
        for button in (self.suggest, self.act):
            group.addButton(button)
            footer.addWidget(button)
        self.suggest.toggled.connect(
            lambda on: self.controls.set_mode("suggest" if on else "act"))
        footer.addStretch(1)
        self.start_button = QPushButton("Start assistant")
        self.start_button.setToolTip("start your assistant in a window of its own, "
                                     "connected to this session (Ctrl+Shift+A)")
        self.start_button.clicked.connect(self.controls.start)
        self.stop_button = QToolButton(text="stop")
        self.stop_button.setToolTip("stop listening: the assistant is disconnected")
        self.stop_button.clicked.connect(lambda: self.controls.allow(False))
        settings = QToolButton(text="settings...")
        settings.setToolTip("which assistant to start and where; the folder it may "
                            "write into; how to connect another client")
        settings.clicked.connect(self.controls.show_settings)
        for button in (self.start_button, self.stop_button, settings):
            footer.addWidget(button)
        column.addLayout(footer)
        self.current: Optional[str] = None      # the id of the proposal shown
        self._index = 0                         # its place, kept when it goes
        self._known: set = set()                # ids seen, to tell a new one
        controls.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        try:
            self._refresh()
        except Exception:
            traceback.print_exc()

    def _refresh(self) -> None:
        server = self.controls.server
        mode = server.assistant.mode
        for button, name in ((self.suggest, "suggest"), (self.act, "act")):
            button.blockSignals(True)
            button.setChecked(mode == name)
            button.blockSignals(False)
        self.start_button.setVisible(not server.clients)
        self.stop_button.setVisible(server.listening)
        if server.running:
            state = f"running {server.running}..."
        elif server.listening:
            names = server.client_names()
            state = (f"connected: {', '.join(names)}" if names
                     else "listening, no assistant connected yet")
        else:
            state = "off: no assistant can connect"
        if self.controls.message:
            state += "\n" + self.controls.message
        self.state.setText(state)

        live = self.controls.live()             # oldest first
        ids = [p.id for p in live]
        new = [i for i in ids if i not in self._known]
        self._known.update(ids)
        if new:
            self.current = new[-1]              # what just arrived
        elif self.current not in ids:
            # dealt with: the one that took its place, or the last
            self.current = ids[min(self._index, len(ids) - 1)] if ids else None
        self.empty.setVisible(not live)
        self.card.setVisible(bool(live))
        if not live:
            return
        self._index = ids.index(self.current)
        proposal = live[self._index]
        from .guide_panel import step_html
        self.text.setText(describe(proposal)
                          + {"opened": "  (opened)", "done": "  (done)"}.get(proposal.status, ""))
        self.text.setToolTip(full_paths(proposal))
        detail = step_html(proposal.step(), fold=3, heading=False)
        self.why.setText(detail)
        self.why.setVisible(bool(detail))
        done = proposal.status == "done"
        self.ask.setVisible(done)
        self.go.setVisible(not done)
        self.dismiss.setToolTip("seen: off the list; it stays done" if done else
                                "dismiss: off the list; the assistant can see you did")
        several = len(live) > 1
        for widget in (self.previous, self.page, self.next):
            widget.setVisible(several)
        self.page.setText(f"{self._index + 1} / {len(live)}")
        self.previous.setEnabled(self._index > 0)
        self.next.setEnabled(self._index < len(live) - 1)
        if proposal.tool in OPENS:
            self.go.setText("Open")
            self.go.setToolTip("the plugin's window with these settings: check them, "
                               "then run it there; that run carries the proposal out")
        else:
            self.go.setText("Do it")
            self.go.setToolTip("do what is proposed, now")

    def _step(self, by: int) -> None:
        live = self.controls.live()
        if live:
            self._index = max(0, min(len(live) - 1, self._index + by))
            self.current = live[self._index].id
        self.refresh()

    def _go(self) -> None:
        proposal = next((p for p in self.controls.live() if p.id == self.current), None)
        if proposal is None:
            return
        if proposal.tool in OPENS:
            self.controls.open_proposal(proposal.id)
        else:
            self.controls.do_proposal(proposal.id)

    def _dismiss(self) -> None:
        if self.current is not None:
            self.controls.dismiss(self.current)

    def _ask(self) -> None:
        if self.current is not None:
            self.controls.ask(self.current)


class FirstStart(QWidget):
    """The first *Start assistant*: one question, which assistant.  The
    settings hold the rest, and nobody needs them to begin."""

    CHOICES = (("claude", "Claude", "Anthropic's Claude Code"),
               ("codex", "Codex", "OpenAI's Codex"),
               ("claude-app", "the Claude app", "you start its session in the app"))

    def __init__(self, controls: AssistantControls, parent=None):
        super().__init__(parent)
        self.controls = controls
        self.setWindowFlag(Qt.Window, True)
        self.setWindowTitle("Start assistant")
        column = QVBoxLayout(self)
        # what it is for, said once where it is first met: most will ask it
        # how to do something, and not know it can do more than chat
        helps = QLabel("Tell it what you need, in plain words.  It can help in "
                       "three ways:<ul style='margin-left:-20px'>"
                       "<li><b>explain</b> how to do it in SMAPpy, and what the "
                       "numbers mean;</li>"
                       "<li><b>suggest</b> the plugin and its settings, and show "
                       "you where in the picture, for you to open and run;</li>"
                       "<li><b>do</b> it for you, in <i>act</i> mode, each step "
                       "undone with Edit, Undo.</li></ul>")
        helps.setWordWrap(True)
        column.addWidget(helps)
        column.addSpacing(6)
        column.addWidget(QLabel("Which assistant should SMAPpy start?"))
        self.group = QButtonGroup(self)
        self.buttons: Dict[str, QRadioButton] = {}
        for n, (key, label, help_) in enumerate(self.CHOICES):
            button = QRadioButton(label)
            button.setToolTip(help_)
            button.setChecked(n == 0)
            self.group.addButton(button)
            self.buttons[key] = button
            column.addWidget(button)
        note = QLabel("It opens in a window of its own and works with your own "
                      "account.  If it is not installed yet, that window offers to "
                      "install it.")
        note.setWordWrap(True)
        note.setStyleSheet(note_style())
        column.addWidget(note)
        column.addSpacing(6)
        # asked once, because it is where its conversations and notes are kept:
        # a folder per dataset would scatter them (`launch`)
        where = QLabel("Which folder should it work in?  Keep it the same: its "
                       "conversations and notes go with the folder.")
        where.setWordWrap(True)
        column.addWidget(where)
        place = QHBoxLayout()
        self.folder = QLineEdit(preferences()["folder"] or str(_default_folder()))
        self.folder.setToolTip("the folder it works in, the same every time; the "
                               "folder of your data is added beside it")
        place.addWidget(self.folder, 1)
        choose = QToolButton(text="choose...")
        choose.clicked.connect(self._choose)
        place.addWidget(choose)
        column.addLayout(place)
        row = QHBoxLayout()
        other = QToolButton(text="another assistant...")
        other.setToolTip("the settings: a command of your own, or how to connect "
                         "an assistant you start yourself")
        other.clicked.connect(self._other)
        row.addWidget(other)
        row.addStretch(1)
        start = QPushButton("Start")
        start.setDefault(True)
        start.clicked.connect(self.start)
        row.addWidget(start)
        column.addLayout(row)

    def chosen(self) -> str:
        return next(k for k, b in self.buttons.items() if b.isChecked())

    def start(self) -> None:
        folder = self.folder.text().strip()
        # the default stays "" in the preferences, so that it follows
        # `launch.default_folder` rather than a path written down once
        save_preferences({"client": self.chosen(),
                          "folder": "" if not folder or Path(folder).expanduser()
                          == _default_folder() else folder})
        self.close()
        self.controls.start()

    def _choose(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "The folder the assistant works in", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def _other(self) -> None:
        self.close()
        self.controls.show_settings()


class ProposalOverlay(QFrame):
    """The list dropped down inside the render window, over the picture's
    top-right corner, under the button: *collapse* folds it back into it."""

    WIDTH = 440

    def __init__(self, controls: AssistantControls, host: QWidget):
        super().__init__(host)
        self.host = host
        self.setFrameShape(QFrame.StyledPanel)
        self.setAutoFillBackground(True)        # over the picture, not see-through
        column = QVBoxLayout(self)
        column.setContentsMargins(8, 4, 8, 8)
        top = QHBoxLayout()
        title = QLabel("Assistant")
        title.setStyleSheet("font-weight: bold")
        top.addWidget(title)
        top.addStretch(1)
        self.collapse_button = QToolButton(text="\u2014", autoRaise=True)
        self.collapse_button.setToolTip("collapse: look at the whole picture first; "
                                        "the button keeps showing what waits")
        self.collapse_button.clicked.connect(self.collapse)
        top.addWidget(self.collapse_button)
        column.addLayout(top)
        self.list = ProposalList(controls, self)
        column.addWidget(self.list)
        host.installEventFilter(self)
        self.hide()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt's name)
        try:
            if watched is self.host and event.type() == QEvent.Resize and self.isVisible():
                self.place()
        except Exception:
            traceback.print_exc()
        return False

    def place(self) -> None:
        width = min(self.WIDTH, max(200, self.host.width() - 16))
        height = min(max(self.sizeHint().height(), 160), max(120, self.host.height() - 16))
        self.setGeometry(self.host.width() - width - 8, 8, width, height)

    def open(self) -> None:
        self.place()
        self.show()
        self.raise_()

    def collapse(self) -> None:
        self.hide()


class AssistantButton(QToolButton):
    """The toolbar's button: the connection, the client, the mode and how
    many proposals wait -- highlighted while they wait out of sight -- and a
    click opens or collapses the list under it (`ProposalOverlay`, inside
    ``host``, the picture).  Made before anything of the assistant is
    imported: ``controls`` is called on the first click."""

    def __init__(self, controls: Callable[[], AssistantControls],
                 host: Optional[QWidget] = None, parent=None):
        super().__init__(parent)
        self._controls = controls
        self._made: Optional[AssistantControls] = None
        self.host = host
        self.overlay: Optional[ProposalOverlay] = None
        self._known = 0                 # proposals there were at the last look
        self._had_live = False
        self._said = ""
        self.setText("Assistant \u25be")
        self.setToolTip("an AI assistant working with this session: who is connected, "
                        "what it may do, what it proposed")
        self.clicked.connect(self.toggle)

    def attach(self, controls: AssistantControls) -> None:
        if self._made is controls:
            return
        self._made = controls
        host = self.host if self.host is not None else self.window()
        self.overlay = ProposalOverlay(controls, host)
        self.overlay.installEventFilter(self)       # shown or hidden: the highlight
        controls.reveal = self.overlay.open
        self._known = len(controls.server.assistant.proposals)
        controls.changed.connect(self._react)
        self.refresh()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt's name)
        if watched is self.overlay and event.type() in (QEvent.Show, QEvent.Hide):
            self.refresh()
        return False

    def toggle(self) -> None:
        try:
            self.attach(self._controls())
            if self.overlay.isVisible():
                self.overlay.collapse()
            else:
                self.overlay.open()
        except Exception:
            traceback.print_exc()

    def _react(self) -> None:
        """Open for what arrives; collapse once nothing is left to do."""
        try:
            controls = self._made
            proposals = controls.server.assistant.proposals
            live = bool(controls.live())
            if len(proposals) > self._known and live:
                self.overlay.open()             # a new proposal
            elif self._had_live and not live:
                self.overlay.collapse()         # the last one dealt with
            if controls.message and controls.message != self._said:
                self.overlay.open()             # something said to the user
            self._known, self._had_live, self._said = len(proposals), live, controls.message
        except Exception:
            traceback.print_exc()
        self.refresh()

    def refresh(self) -> None:
        try:
            controls = self._made
            if controls is None:
                return
            server = controls.server
            count = len(controls.live())
            waiting = count and not (self.overlay is not None and self.overlay.isVisible())
            if not server.listening and not count:
                self.setText("Assistant \u25be")
                self.setStyleSheet("")
                return
            dot = "\u25cf" if server.clients else "\u25cb"
            name = controls.client_label() or "Assistant"
            text = f"{dot} {name} \u00b7 {server.assistant.mode}"
            if count:
                text += f" \u00b7 {count}"
            self.setText(text + " \u25be")
            self.setStyleSheet(f"QToolButton {{ {NEW_STYLE} }}" if waiting else "")
        except Exception:
            traceback.print_exc()


class AssistantSettings(QWidget):
    """What is set once: the client, the folders, the mode to start in;
    listening; how to connect a client SMAPpy does not start."""

    def __init__(self, session, controls: Optional[AssistantControls] = None, parent=None):
        super().__init__(parent)
        from ..assistant import launch
        self.controls = controls or AssistantControls(session, parent=self)
        self.setWindowFlag(Qt.Window, True)
        self.setWindowTitle("Assistant settings")
        prefs = preferences()
        column = QVBoxLayout(self)
        top = QHBoxLayout()
        self.allow = QCheckBox("allow connections")
        self.allow.setToolTip("listen for an assistant's client on this computer "
                              "(only your user can connect)")
        self.allow.toggled.connect(self.controls.allow)
        help_ = QToolButton(text="?", autoRaise=True)
        help_.setToolTip("what the assistant can do here, and how to connect one")
        help_.clicked.connect(self.show_help)
        top.addWidget(self.allow)
        top.addStretch(1)
        top.addWidget(help_)
        column.addLayout(top)
        self.state = QLabel("")
        self.state.setWordWrap(True)
        self.state.setStyleSheet(note_style())
        column.addWidget(self.state)

        grid = QGridLayout()
        grid.addWidget(QLabel("assistant"), 0, 0)
        self.client = QComboBox()
        self.client.addItem("choose...", "")
        for key, client in launch.CLIENTS.items():
            self.client.addItem(client.label, key)
        self.client.setCurrentIndex(max(0, self.client.findData(prefs["client"])))
        self.client.setToolTip("what Start assistant starts")
        self.client.currentIndexChanged.connect(self._client_changed)
        grid.addWidget(self.client, 0, 1, 1, 2)
        self.command_label = QLabel("command")
        self.command = QLineEdit(prefs["command"])
        self.command.setPlaceholderText("e.g. myagent --mcp {config}")
        self.command.setToolTip("run in a terminal; {server} is the command that "
                                "reaches this window, {config} a JSON file naming it")
        self.command.editingFinished.connect(
            lambda: save_preferences({"command": self.command.text()}))
        grid.addWidget(self.command_label, 1, 0)
        grid.addWidget(self.command, 1, 1, 1, 2)

        self.folder_label = QLabel("works in")
        grid.addWidget(self.folder_label, 2, 0)
        self.folder = QLabel("")
        self.folder.setWordWrap(True)
        self.folder.setTextInteractionFlags(Qt.TextSelectableByMouse)
        grid.addWidget(self.folder, 2, 1)
        folder_buttons = QHBoxLayout()
        folder_button = self.folder_button = QToolButton(text="choose...")
        folder_button.setToolTip("the folder the assistant starts in, the same every "
                                 "time: its conversations and notes are kept by it")
        folder_button.clicked.connect(self._choose_folder)
        self.default = QToolButton(text="default")
        self.default.setToolTip(f"back to {_default_folder()}")
        self.default.clicked.connect(lambda: (save_preferences({"folder": ""}), self.refresh()))
        folder_buttons.addWidget(folder_button)
        folder_buttons.addWidget(self.default)
        grid.addLayout(folder_buttons, 2, 2)

        grid.addWidget(QLabel("writes under"), 3, 0)
        self.output = QLabel("")
        self.output.setWordWrap(True)
        self.output.setTextInteractionFlags(Qt.TextSelectableByMouse)
        grid.addWidget(self.output, 3, 1)
        out_buttons = QHBoxLayout()
        choose = QToolButton(text="choose...")
        choose.setToolTip("the only folder the assistant may write files into")
        choose.clicked.connect(self._choose_output)
        self.follow = QToolButton(text="follow file")
        self.follow.setToolTip("the folder of the first open file, as it changes")
        self.follow.clicked.connect(self._follow_file)
        out_buttons.addWidget(choose)
        out_buttons.addWidget(self.follow)
        grid.addLayout(out_buttons, 3, 2)
        grid.setColumnStretch(1, 1)
        column.addLayout(grid)

        # the mode each start, both choices in sight: a tick for one of two
        # left the other to be guessed
        modes = QHBoxLayout()
        modes.addWidget(QLabel("starts in"))
        self.start_suggest = QRadioButton("suggest")
        self.start_suggest.setToolTip("it reads and tries; what it would change "
                                      "waits for you")
        self.start_act = QRadioButton("act")
        self.start_act.setToolTip("it changes the session itself")
        start_mode = QButtonGroup(self)
        for button in (self.start_suggest, self.start_act):
            start_mode.addButton(button)
            modes.addWidget(button)
        modes.addStretch(1)
        (self.start_suggest if prefs["mode"] == "suggest" else self.start_act).setChecked(True)
        self.start_suggest.toggled.connect(
            lambda on: save_preferences({"mode": "suggest" if on else "act"}))
        column.addLayout(modes)
        self.at_start = QCheckBox("allow connections when SMAPpy starts")
        self.at_start.setChecked(prefs["allow_at_start"])
        self.at_start.toggled.connect(lambda on: save_preferences({"allow_at_start": on}))
        self.pre_allow = QCheckBox("Claude Code uses SMAPpy's tools without asking")
        self.pre_allow.setChecked(prefs["pre_allow"])
        self.pre_allow.setToolTip("what the assistant may change is decided by suggest "
                                  "and act here; its shell and files still ask")
        self.pre_allow.toggled.connect(lambda on: save_preferences({"pre_allow": on}))
        self.show_runs = QCheckBox("show its runs in the plugins' panels")
        self.show_runs.setChecked(prefs["show_runs"])
        self.show_runs.setToolTip("in act mode, each run it makes opens the plugin's "
                                  "section or window, fills it in and presses Run, so you "
                                  "see it, its progress and its figures, and can stop it")
        self.show_runs.toggled.connect(self._show_runs)
        self.close_terminal = QCheckBox("close its terminal when SMAPpy quits")
        self.close_terminal.setChecked(prefs["close_terminal"])
        self.close_terminal.setToolTip("left open, it keeps SMAPpy's files in use, which "
                                       "holds up an update or a restart")
        self.close_terminal.toggled.connect(
            lambda on: save_preferences({"close_terminal": on}))
        for box in (self.at_start, self.pre_allow, self.show_runs, self.close_terminal):
            column.addWidget(box)

        # for "one I start myself": what to give that client
        self.other = QWidget()
        other = QHBoxLayout(self.other)
        other.setContentsMargins(0, 0, 0, 0)
        other.addWidget(QLabel("connect it with"))
        copy_command = QToolButton(text="copy command")
        copy_command.setToolTip("the command an MCP client runs to reach this window")
        copy_command.clicked.connect(self._copy_command)
        copy_json = QToolButton(text="copy JSON")
        copy_json.setToolTip("the mcpServers entry most clients' settings take")
        copy_json.clicked.connect(self._copy_json)
        other.addWidget(copy_command)
        other.addWidget(copy_json)
        other.addStretch(1)
        grid.addWidget(self.other, 1, 1, 1, 2)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        start = QPushButton("Start assistant")
        start.setToolTip("listen, start the assistant chosen above and place it "
                         "beside the picture")
        start.clicked.connect(self._start)
        buttons.addWidget(start)
        column.addLayout(buttons)
        column.addStretch(1)

        self.controls.changed.connect(self.refresh)
        self._client_changed()
        self.resize(520, 380)

    def refresh(self) -> None:
        try:
            server = self.controls.server
            self.allow.blockSignals(True)
            self.allow.setChecked(server.listening)
            self.allow.blockSignals(False)
            names = server.client_names()
            if server.listening:
                state = "listening -- " + (f"connected: {', '.join(names)}"
                                           if names else "nobody connected yet")
            elif server.error:
                state = f"could not listen: {server.error}"
            else:
                state = "off: no assistant can connect"
            if self.controls.message:
                state += "\n" + self.controls.message
            self.state.setText(state)
            self.output.setText(str(server.assistant.output))
            self.follow.setEnabled(server.output_pinned)
            folder = preferences()["folder"]
            self.folder.setText(folder or str(_default_folder()))
            self.default.setEnabled(bool(folder))
        except Exception:
            traceback.print_exc()

    def _client_changed(self, *_) -> None:
        key = self.client.currentData() or ""
        if key != preferences()["client"]:
            save_preferences({"client": key})
        # each choice shows what it needs, and nothing else
        own = key == "command"
        self.command_label.setVisible(own)
        self.command.setVisible(own)
        self.other.setVisible(key == "manual")
        for widget in (self.folder_label, self.folder, self.folder_button, self.default):
            widget.setVisible(key != "manual")      # it starts wherever its user does
        self.pre_allow.setVisible(key == "claude")
        from ..assistant.launch import CLIENTS
        self.close_terminal.setVisible(key in CLIENTS and CLIENTS[key].terminal)
        self.refresh()

    def _show_runs(self, on: bool) -> None:
        save_preferences({"show_runs": on})
        self.controls.show_runs(on)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "The folder the assistant starts in", preferences()["folder"]
            or str(_default_folder()))
        if folder:
            save_preferences({"folder": folder})
            self.refresh()

    def _choose_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "The folder the assistant may write into",
            str(self.controls.server.assistant.output))
        if folder:
            save_preferences({"output": folder})
            self.controls.server.set_output(folder)

    def _follow_file(self) -> None:
        save_preferences({"output": ""})
        self.controls.server.set_output(None)

    def _copy_command(self) -> None:
        import subprocess
        from ..assistant.launch import server_command
        QApplication.clipboard().setText(subprocess.list2cmdline(server_command()))

    def _copy_json(self) -> None:
        from ..assistant.launch import mcp_config
        QApplication.clipboard().setText(json.dumps(mcp_config(), indent=1))

    def _start(self) -> None:
        save_preferences({"command": self.command.text()})
        self.controls.start()

    def show_help(self) -> None:
        from .help_window import show_help
        show_help("Panels/Assistant", self)
