"""A guide in the GUI: the assistant's plan, made by the user step by step.

`smappy.guide` is the plan and its checks; this is the window beside the
panels that walks through it (`docs/ai-integration.md`, "Guided
suggestions"), shaped by one rule: **the user makes every step**.

* *Do next* brings the step's place forward.  A plugin's panel -- its section
  where it is pinned, else its window -- is filled in with the step's values
  and the fields the step explains are outlined (`GuiAccess.focus`); the run
  is the user's, with the panel's own Run, after changing any value.  An
  action is one click, as a proposal's *Do it*; a place to look at is only
  brought forward.
* The panel's next run is the step's: when it ends, the step is done, its
  checks show -- the condition on its numbers, the plugin's warnings and
  notice -- and the list moves on.  A run that failed or was stopped leaves
  the step open.
* *Ask the assistant* is what a failed check offers: MCP cannot wake the
  model, so the question is put on the clipboard and the assistant's window
  brought forward, and the assistant reads the guide's state itself
  (`read_guide`).
* A finished guide saves as an ordinary chain (`Guide.to_chain`).

A window of its own, never taking the focus from the panels it points at,
placed beside the control window.  It is made by the assistant's controls
(`AssistantControls.guides`), so nothing of it is imported until a guide is
written or *Assistant > Guide* is asked for.
"""
from __future__ import annotations

import traceback
from typing import Optional

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QPushButton, QScrollArea,
                               QToolButton, QVBoxLayout, QWidget)

from .widgets import note_style

def open_in_panel(controls, path: str, settings, fields=(), focus=True):
    """``path``'s panel where the user would work -- its section in its tab
    where it is pinned, else its window -- filled with ``settings`` and
    ``fields`` outlined: a guide step's *Do next* and a proposal's *Open*.
    Returns ``(panel, said)``, ``said`` why nothing was outlined, or "".
    ``controls`` the `AssistantControls`."""
    panel = controls.find_panel(path) if (controls.find_panel is not None and path) else None
    if panel is None:
        window = controls.open_plugin(path)
        panel = getattr(window, "panel", None)
    if panel is None:
        raise RuntimeError(f"{path} has no panel to open")
    if settings is not None:
        panel.take_settings(settings)
    said = outline(controls.server.assistant.gui, path, fields) if focus else ""
    return panel, said


def outline(gui, name: str, fields) -> str:
    """``name`` forward with ``fields`` outlined (`GuiAccess.focus`); "" or why
    not.  Without the main window's reading of its panels nothing is."""
    if gui is None:
        return ""
    try:
        gui.focus(name, list(fields))
    except Exception as error:      # outlining is a help; the step stands without it
        return f"(could not outline {', '.join(fields) or name}: {error})"
    return ""


def panel_notice(panel) -> str:
    """The notice under a panel's form, if it shows one."""
    notice = getattr(panel, "notice", None)
    return notice.text() if notice is not None and not notice.isHidden() else ""


def ask_assistant(text: str) -> str:
    """*Ask the assistant*: MCP cannot wake the model, so ``text`` goes on the
    clipboard and the assistant's window comes forward.  What to tell the user."""
    QApplication.clipboard().setText(text)
    raised = False
    try:
        from ..assistant import launch
        raised = launch.raise_terminal()
    except Exception:
        pass
    return ("The question is on the clipboard: paste it into the assistant's window"
            + (", which is in front." if raised else "."))


MARKS = {"todo": "○", "opened": "◔", "done": "✓", "skipped": "–"}
BAD = "color: #e0453a;"
OK = "color: #2e9a4a;"


class GuideControls(QObject):
    """The guide shown and what its buttons do: the assistant's ``guides``
    (`Assistant.write_guide`, `read_guide`)."""

    changed = Signal()

    def __init__(self, controls, parent=None):
        super().__init__(parent)
        self.controls = controls                # the `AssistantControls`
        self.guide = None
        self.window: Optional[GuideWindow] = None
        self.message = ""
        self._watched = None                    # (panel, step index) waiting for a run
        self._before: set = set()               # the table's columns when it was opened

    # ------------------------------------------------------ for the assistant
    def show(self, guide) -> None:
        self.guide = guide
        self.message = ""
        self._watched = None
        self.open_window()
        self.changed.emit()

    def current(self):
        return self.guide

    # ------------------------------------------------------------- the window
    def open_window(self):
        if self.window is None:
            self.window = GuideWindow(self, self.controls.beside)
        self.window.place()
        self.window.show()
        self.window.raise_()
        return self.window

    def say(self, text: str) -> None:
        self.message = text
        self.changed.emit()

    @property
    def assistant(self):
        return self.controls.server.assistant

    # ------------------------------------------------------------ the steps
    def do_next(self, index: Optional[int] = None) -> None:
        """Step ``index`` (the current one by default) where the user makes it."""
        guide = self.guide
        if guide is None:
            return
        index = guide.current() if index is None else index
        if index is None:
            return
        step = guide.steps[index]
        self.message = ""
        try:
            missing = guide.missing(index, self._columns())
            if step.kind == "plugin":
                self._open_plugin(index)
            elif step.kind == "action":
                self._do_action(index)
            else:
                self._look(index)
            if missing:
                self.message = "This step " + "; ".join(missing) + "."
        except Exception as error:
            traceback.print_exc()
            self.message = f"could not open step {index + 1}: {error}"
        self.changed.emit()

    def _open_plugin(self, index: int) -> None:
        step = self.guide.steps[index]
        settings = self.assistant.settings_for(step.plugin, step.values)
        panel, said = open_in_panel(self.controls, step.plugin, settings, step.outlined())
        self._watch(panel, index)
        step.status = "opened"
        self.message = said

    def _do_action(self, index: int) -> None:
        step = self.guide.steps[index]
        actions = self.assistant.actions() if self.assistant.actions is not None else {}
        action = actions.get(step.action)
        if action is None:
            raise RuntimeError(f"there is no action {step.action!r} in this window")
        self._before = self._columns()
        action.run(**step.arguments)
        step.status = "done"
        step.made = sorted(self._columns() - self._before)

    def _look(self, index: int) -> None:
        step = self.guide.steps[index]
        self._focus(step.window, step.outlined())
        step.status = "done"

    def _focus(self, name: str, fields) -> None:
        self.message = outline(self.assistant.gui, name, fields)

    def skip(self, index: Optional[int] = None) -> None:
        guide = self.guide
        index = guide.current() if (guide is not None and index is None) else index
        if index is None:
            return
        guide.steps[index].status = "skipped"
        if self._watched is not None and self._watched[1] == index:
            self._watched = None
        self.changed.emit()

    # ------------------------------------------------------------ the run
    def _watch(self, panel, index: int) -> None:
        """The panel's next run is step ``index``'s."""
        if not getattr(panel, "_guide_listening", False):
            panel._guide_listening = True
            panel.ended.connect(lambda kind, payload, panel=panel:
                                self._ended(panel, kind, payload))
        self._watched = (panel, index)
        self._before = self._columns()

    def _ended(self, panel, kind: str, payload) -> None:
        try:
            if self._watched is None or self._watched[0] is not panel:
                return
            if kind != "done" or getattr(panel, "job", "run") != "run":
                return                  # a preview, a failure, a stop: the step stays open
            index = self._watched[1]
            self._watched = None
            self.ran(index, payload, list(getattr(panel, "run_warnings", [])),
                     panel_notice(panel))
        except Exception:
            traceback.print_exc()

    def ran(self, index: int, result, warnings=(), notice: str = "") -> None:
        """Step ``index`` ran: it is done, with what it ran with and its checks."""
        from .. import guide as guides
        from ..chain import _plain
        from ..plugins import settings_values
        step = self.guide.steps[index]
        step.status = "done"
        if getattr(result, "settings", None) is not None:
            try:
                step.ran_with = _plain(settings_values(result.settings))
            except Exception:
                step.ran_with = None
        step.outcome = guides.outcome_of(step, result, warnings, notice)
        step.made = sorted(self._columns() - self._before)
        try:
            step.result = self.assistant.keep_run(step.plugin, result)
        except Exception:
            step.result = ""
        self.changed.emit()

    def _columns(self) -> set:
        try:
            return set(self.controls.session.locs.columns)
        except Exception:
            return set()

    # ------------------------------------------------------------ the rest
    def question(self, index: int) -> str:
        """What *Ask the assistant* puts on the clipboard."""
        step = self.guide.steps[index]
        lines = [f"In the guide \"{self.guide.title}\", step {index + 1} "
                 f"({step.title}) did not come out as expected."]
        outcome = step.outcome
        if outcome is not None:
            if outcome.passed is False:
                lines.append(f"Its check: {outcome.said}.")
            if outcome.warnings:
                lines.append("It warned: " + "; ".join(outcome.warnings))
        changed = step.changed()
        if changed:
            lines.append("I changed: " + ", ".join(f"{k} from {a} to {b}"
                                                     for k, (a, b) in changed.items()))
        lines.append("Please read the guide (read_guide) and help me with it.")
        return "  ".join(lines)

    def ask(self, index: int) -> str:
        text = self.question(index)
        self.say(ask_assistant(text))
        return text

    def save_chain(self, name: str):
        """The guide as a chain in the user's chains, where the Plugins menu
        and a batch find it.  Returns the file."""
        from .. import plugins
        from ..assistant.knowledge import _slug
        from ..chain import write
        spec = self.guide.to_chain(name)
        target = plugins.chains_dir() / f"{_slug(name)}.chain.yaml"
        if target.exists():
            raise FileExistsError(f"{target} exists; choose another name")
        write(spec, target)
        plugins.discover(force=True)
        self.say(f"Saved as a chain: {target.name}, under Analysis/Chains")
        return target


class GuideWindow(QWidget):
    """The steps, the one chosen written out, and what to do with it."""

    def __init__(self, controls: GuideControls, beside: Optional[QWidget] = None):
        super().__init__(None, Qt.Window)
        self.controls = controls
        self.beside = beside
        self.setWindowTitle("Guide")
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.resize(360, 560)
        column = QVBoxLayout(self)
        self.title = QLabel("")
        self.title.setWordWrap(True)
        self.title.setStyleSheet("font-weight: bold;")
        self.description = QLabel("")
        self.description.setWordWrap(True)
        self.description.setStyleSheet(note_style())
        column.addWidget(self.title)
        column.addWidget(self.description)
        self.steps = QListWidget()
        self.steps.setMaximumHeight(170)
        self.steps.currentRowChanged.connect(lambda _: self._show_step())
        column.addWidget(self.steps)

        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.RichText)
        self.detail.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(self.detail)
        column.addWidget(scroll, 1)

        row = QHBoxLayout()
        self.next_button = QPushButton("Do next")
        self.next_button.setToolTip("bring this step forward, filled in, its fields "
                                    "outlined: you run it there")
        self.next_button.clicked.connect(self._do)
        self.skip_button = QToolButton(text="skip")
        self.skip_button.setToolTip("pass over this step")
        self.skip_button.clicked.connect(self._skip)
        self.ask_button = QPushButton("Ask the assistant")
        self.ask_button.setToolTip("put a question about this step on the clipboard and "
                                   "bring the assistant's window forward")
        self.ask_button.clicked.connect(self._ask)
        for widget in (self.next_button, self.skip_button, self.ask_button):
            row.addWidget(widget)
        row.addStretch(1)
        column.addLayout(row)
        self.state = QLabel("")
        self.state.setWordWrap(True)
        self.state.setStyleSheet(note_style())
        column.addWidget(self.state)
        footer = QHBoxLayout()
        footer.addStretch(1)
        self.save_button = QToolButton(text="Save as chain...")
        self.save_button.setToolTip("the steps with the values you ran them with, as a "
                                    "chain that runs again without guidance")
        self.save_button.clicked.connect(self._save)
        footer.addWidget(self.save_button)
        column.addLayout(footer)
        controls.changed.connect(self.refresh)
        self.refresh()

    def place(self) -> None:
        """Beside the control window, on its left where there is room."""
        anchor = self.window_anchor()
        if anchor is None:
            return
        frame = anchor.frameGeometry()
        screen = anchor.screen().availableGeometry()
        x = frame.left() - self.width() - 8
        if x < screen.left():
            x = min(frame.right() + 8, screen.right() - self.width())
        self.move(max(screen.left(), x), max(screen.top(), frame.top()))

    def window_anchor(self) -> Optional[QWidget]:
        app = QApplication.instance()
        for widget in app.topLevelWidgets() if app is not None else ():
            if type(widget).__name__ == "ControlWindow" and widget.isVisible():
                return widget
        return self.beside if self.beside is not None and self.beside.isVisible() else None

    # ---------------------------------------------------------------- shown
    def refresh(self) -> None:
        try:
            self._refresh()
        except Exception:
            traceback.print_exc()

    def _refresh(self) -> None:
        guide = self.controls.guide
        self.title.setText(guide.title if guide is not None else "No guide")
        self.description.setText(guide.description if guide is not None else
                                 "Ask the assistant to guide you through a task: it writes "
                                 "the steps here, and you make them.")
        self.description.setVisible(bool(self.description.text()))
        chosen = self.steps.currentRow()
        self.steps.blockSignals(True)
        self.steps.clear()
        current = guide.current() if guide is not None else None
        for i, step in enumerate(guide.steps if guide is not None else ()):
            mark = MARKS.get(step.status, "")
            if step.outcome is not None and step.outcome.troubled:
                mark = "!"
            item = QListWidgetItem(f"{mark}  {i + 1}. {step.title}")
            if i == current:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.steps.addItem(item)
        self.steps.blockSignals(False)
        if guide is not None and guide.steps:
            if chosen < 0 or chosen >= len(guide.steps) or \
                    guide.steps[chosen].status in ("done", "skipped") and current is not None:
                chosen = current if current is not None else len(guide.steps) - 1
            self.steps.setCurrentRow(chosen)
        self.state.setText(self.controls.message)
        self.state.setVisible(bool(self.controls.message))
        self.save_button.setEnabled(guide is not None and
                                    any(s.kind == "plugin" for s in guide.steps))
        self._show_step()

    def _chosen(self):
        guide = self.controls.guide
        row = self.steps.currentRow()
        if guide is None or not 0 <= row < len(guide.steps):
            return None, None
        return row, guide.steps[row]

    def _show_step(self) -> None:
        row, step = self._chosen()
        if step is None:
            self.detail.setText("")
            for b in (self.next_button, self.skip_button, self.ask_button):
                b.setEnabled(False)
            return
        self.detail.setText(step_html(step))
        open_ = step.status in ("todo", "opened")
        self.next_button.setEnabled(True)
        self.next_button.setText("Do next" if open_ else "Again")
        self.skip_button.setEnabled(open_)
        self.ask_button.setVisible(step.outcome is not None and step.outcome.troubled)
        self.ask_button.setEnabled(True)

    # ---------------------------------------------------------------- clicks
    def _do(self) -> None:
        row, step = self._chosen()
        if step is not None:
            self.controls.do_next(row)

    def _skip(self) -> None:
        row, step = self._chosen()
        if step is not None:
            self.controls.skip(row)

    def _ask(self) -> None:
        row, step = self._chosen()
        if step is not None:
            self.controls.ask(row)

    def _save(self) -> None:
        from PySide6.QtWidgets import QInputDialog
        guide = self.controls.guide
        if guide is None:
            return
        name, ok = QInputDialog.getText(self, "Save as chain", "Name of the chain:",
                                        text=guide.title)
        if not ok or not name.strip():
            return
        try:
            self.controls.save_chain(name.strip())
        except Exception as error:
            self.controls.say(f"not saved: {error}")


def _esc(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace("\n", "<br>"))


def step_html(step, fold: int = 0, heading: bool = True) -> str:
    """A step written out: what, why, the values, what to look at, its checks.
    ``fold`` shows that many values and says how many more (0: all), for a
    proposal's card over the picture; without ``heading`` the title is left
    to the card's own line."""
    parts = []
    where = {"plugin": step.plugin, "action": step.action,
             "look": step.window}.get(step.kind, "")
    if heading:
        parts.append(f"<b>{_esc(step.title)}</b><br><span style='color: gray'>"
                     f"{_esc(where)}</span>")
    if step.why:
        parts.append(_esc(step.why))
    if step.values:
        changed = step.changed()
        rows = []
        for name, value in step.values.items():
            line = f"{_esc(name)} = {_esc(value)}"
            if name in changed:
                line += f" &nbsp;(you ran {_esc(changed[name][1])})"
            rows.append(line)
        if fold and len(rows) > fold:
            rows = rows[:fold] + [f"<span style='color: gray'>and {len(rows) - fold} "
                                  "more, in the panel</span>"]
        parts.append("<i>suggested:</i><br>" + "<br>".join(rows))
    if step.arguments:
        parts.append("<i>with:</i> " + ", ".join(f"{_esc(k)} = {_esc(v)}"
                                                 for k, v in step.arguments.items()))
    if step.needs:
        parts.append("<i>needs:</i> " + ", ".join(_esc(n) for n in step.needs))
    if step.look:
        parts.append("<i>then look at:</i> " + _esc(step.look))
    if step.good:
        parts.append("<i>a good result:</i> " + _esc(step.good))
    outcome = step.outcome
    if outcome is not None:
        checks = []
        if outcome.said:
            colour = BAD if outcome.passed is False else OK if outcome.passed else ""
            checks.append(f"<span style='{colour}'>{_esc(outcome.said)}</span>")
        for warning in outcome.warnings:
            checks.append(f"<span style='{BAD}'>warning: {_esc(warning)}</span>")
        if outcome.notice:
            checks.append(f"<span style='{BAD}'>{_esc(outcome.notice)}</span>")
        if checks:
            parts.append("<i>checks:</i><br>" + "<br>".join(checks))
    elif step.check:
        parts.append("<i>checked after the run:</i> " + _esc(step.check))
    if step.made:
        parts.append("<i>added:</i> " + ", ".join(_esc(m) for m in step.made))
    return "<br><br>".join(parts)
