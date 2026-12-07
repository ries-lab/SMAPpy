"""What is running, said at the foot of the control window where it is seen.

A load says its stage in the status bar's message, and a plugin run in its
own panel -- which may be folded, on another tab, or behind a window.  Plain
grey text that changes every second read as a quiet window, and users asked
whether anything was happening at all.  So every long task -- a file being
read, a plugin's run -- registers here, and the control window's status bar
carries one indicator for all of them: a turning arc and the task's name on
the palette's highlight, with a clock.  It is there only while something
runs, so its appearing is the signal.

A Preview registers (a fitter's takes seconds); follow-ROI steps do not:
they are over in a moment and an indicator flashing on every drag is noise.
Nor does what runs in a process of its own and blocks nothing here -- a
batch, a DECODE training on its host: their windows have their own clocks.

**When it has ended, the mark says how** (2026-12): a failure was said only
in red in its own panel, folded or on another tab, and the mark that had
turned for minutes simply went.  So a *proper action* -- a plugin's Run,
*Measure all*, a file opened or saved, an error nobody caught -- leaves its
outcome (`Activity.finish`) in the mark until the next proper action: grey
"Spline 3D done (4:12)", orange with warnings, red when it failed.  What is
not one -- a Preview, a follow-ROI step, an ROI measured on selection, a
redraw -- turns the spinner and leaves the last outcome as it was, so its
warning is not replaced by a redraw.  The newest outcome wins, and a failure
not yet looked at is still counted beside it ("1 earlier failed"); a click
opens the newest one not yet looked at (its panel, its details), a right
click lists the last `KEEP`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, Hashable, List, Optional, Tuple

from PySide6.QtCore import QElapsedTimer, QObject, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QPainter, QPalette, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QSizePolicy, QWidget

#: how many outcomes the right-click list keeps
KEEP = 10
#: the longest name the mark shows, cut in the middle beyond: a file's name
#: ("open 2026-12-01_npc_U2OS_cell3_sml.h5") would fill the bar on its own
NAME_CHARS = 20
#: the outcomes, and their colours: mid tones that read on light and dark
STATES = ("done", "warnings", "failed", "stopped")
COLOURS = {"warnings": "#c06000", "failed": "#e0453a"}


@dataclass
class Outcome:
    """How a proper action ended (`Activity.finish`)."""
    name: str                      # "Spline 3D", "opening cell3.h5"
    state: str                     # one of `STATES`
    seconds: int = 0
    detail: str = ""               # the result's first line, the error, the warnings
    open: Optional[Callable[[], None]] = None   # brings it forward: its panel, its details
    count: int = 0                 # the warnings
    at: str = ""                   # when it ended, "14:32"
    seen: bool = False

    def text(self, full: bool = False) -> str:
        """The mark's words: short, the window is narrow -- a long name cut
        in the middle, unless ``full``."""
        name = self.name
        if not full and len(name) > NAME_CHARS:
            half = (NAME_CHARS - 1) // 2
            name = name[:half] + "\u2026" + name[-half:]
        if self.state == "failed":
            return f"{name} failed"
        if self.state == "stopped":
            return f"{name} stopped"
        if self.state == "warnings":
            return f"{name}: {self.count} warning{'s' if self.count != 1 else ''}"
        return f"{name} done" + (f" ({_clock(self.seconds)})" if self.seconds else "")

    def line(self) -> str:
        """One line of the list: when, what, and the first line of why."""
        first = self.detail.strip().splitlines()[0] if self.detail.strip() else ""
        return f"{self.at}  {self.text(full=True)}" + (f" -- {first[:80]}" if first else "")


class Activity(QObject):
    """The tasks running now, by a key their owner chooses."""

    changed = Signal()
    # an outcome from another thread (an error nobody caught, on a worker),
    # handed to the GUI thread before the list is touched
    _posted = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._tasks: Dict[Hashable, Tuple[str, QElapsedTimer]] = {}
        self.outcomes: List[Outcome] = []         # the newest last
        self._posted.connect(self._add, Qt.QueuedConnection)

    def begin(self, key: Hashable, name: str) -> None:
        clock = QElapsedTimer()
        clock.start()
        self._tasks[key] = (name, clock)
        self.changed.emit()

    def end(self, key: Hashable) -> None:
        if self._tasks.pop(key, None) is not None:
            self.changed.emit()

    def tasks(self):
        """``[(name, seconds)]``, the oldest first."""
        return [(name, clock.elapsed() // 1000) for name, clock in self._tasks.values()]

    def finish(self, name: str, state: str = "done", seconds: int = 0, detail: str = "",
               open: Optional[Callable[[], None]] = None, count: int = 0) -> Outcome:
        """A proper action ended: its outcome is the mark's until the next.
        Callable from any thread."""
        if state not in STATES:
            raise ValueError(f"state {state!r} is not one of {STATES}")
        outcome = Outcome(name, state, int(seconds), detail, open, count,
                          time.strftime("%H:%M"), seen=state in ("done", "stopped"))
        if QThread.currentThread() is self.thread():
            self._add(outcome)
        else:
            self._posted.emit(outcome)
        return outcome

    def _add(self, outcome: Outcome) -> None:
        self.outcomes = (self.outcomes + [outcome])[-KEEP:]
        self.changed.emit()

    def last(self) -> Optional[Outcome]:
        return self.outcomes[-1] if self.outcomes else None

    def earlier_failed(self) -> int:
        """Failures before the newest outcome not yet looked at."""
        return sum(1 for o in self.outcomes[:-1] if o.state == "failed" and not o.seen)

    def open(self, outcome: Optional[Outcome] = None) -> None:
        """Look at ``outcome`` -- by default the newest not yet seen, else
        the newest: its panel brought forward, its details shown."""
        if outcome is None:
            unseen = [o for o in self.outcomes if not o.seen]
            outcome = unseen[-1] if unseen else self.last()
        if outcome is None:
            return
        outcome.seen = True
        self.changed.emit()
        if outcome.open is not None:
            try:
                # a window it opens without a parent is kept here, or Python
                # would let it go as soon as it is shown
                self._opened = outcome.open()
            except Exception as error:          # noqa: BLE001 -- a slot never raises
                print(f"opening {outcome.name}: {error}")

    def clear(self) -> None:
        self.outcomes = []
        self.changed.emit()


_ACTIVITY: Optional[Activity] = None


def activity() -> Activity:
    """The one list of what runs; made on first use, on the GUI thread."""
    global _ACTIVITY
    if _ACTIVITY is None:
        _ACTIVITY = Activity()
    return _ACTIVITY


def while_running(thread, name: str) -> None:
    """Shown from now until ``thread`` (a QThread) finishes, however it ends."""
    key = ("thread", id(thread))
    activity().begin(key, name)
    thread.finished.connect(lambda key=key: activity().end(key))


def _clock(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


def outcome_summary(source: "Activity") -> Tuple[str, str, str]:
    """The mark when nothing runs: the newest outcome's words and colour, and
    the failures before it not yet looked at ("1 earlier failed", red)."""
    last = source.last()
    if last is None:
        return "", "", ""
    earlier = source.earlier_failed()
    return (last.text(), COLOURS.get(last.state, ""),
            f"+{earlier} failed" if earlier else "")


def summary(tasks) -> str:
    """One short line for a narrow bar: the window is 380 px wide."""
    if not tasks:
        return ""
    if len(tasks) == 1:
        name, seconds = tasks[0]
        return f"{name}  {_clock(seconds)}"
    return f"{len(tasks)} running  {_clock(max(s for _, s in tasks))}"


class Spinner(QWidget):
    """A quarter arc that turns: drawn, not a glyph, so no font lacks it."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._step)
        self.setFixedSize(QSize(14, 14))

    def start(self) -> None:
        self._timer.start(60)

    def stop(self) -> None:
        self._timer.stop()

    def _step(self) -> None:
        self._angle = (self._angle - 30) % 360
        self.update()

    def paintEvent(self, event) -> None:            # noqa: N802 (Qt's name)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(self.palette().color(QPalette.HighlightedText), 2)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        rect = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        painter.drawArc(rect, self._angle * 16, 270 * 16)


class ActivityIndicator(QWidget):
    """The status bar's indicator: the spinner while something runs, then how
    the last proper action ended; hidden before there is either."""

    def __init__(self, parent=None, source: Optional[Activity] = None) -> None:
        super().__init__(parent)
        self.source = source or activity()
        self.setObjectName("activity")
        # the highlight reads on light and dark alike, and is what a
        # selection looks like: the palette's own "this one, now"
        self.setAutoFillBackground(True)
        self.setBackgroundRole(QPalette.Highlight)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 1, 8, 1)
        layout.setSpacing(5)
        self.spinner = Spinner(self)
        self.label = QLabel(self)
        self.label.setForegroundRole(QPalette.HighlightedText)
        font = self.label.font()
        font.setBold(True)
        self.label.setFont(font)
        self.label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        layout.addWidget(self.spinner)
        layout.addWidget(self.label)
        # the clock, once a second; the spinner turns on its own timer
        self._ticker = QTimer(self)
        self._ticker.timeout.connect(self.refresh)
        self.source.changed.connect(self.refresh)
        self.setCursor(Qt.PointingHandCursor)
        # its whole width, always: the message beside it stretches and is
        # what gives way (`status_bar.MessageLine`, elided)
        self.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Preferred)
        self.label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Preferred)
        self.refresh()

    def _running_look(self, running: bool) -> None:
        """The highlight with white words while something runs; plain, the
        outcome's colour on the words, once it has ended."""
        self.setAutoFillBackground(running)
        self.spinner.setVisible(running)
        self.label.setForegroundRole(QPalette.HighlightedText if running
                                     else QPalette.WindowText)

    def refresh(self) -> None:
        tasks = self.source.tasks()
        if not tasks:
            self._ticker.stop()
            self.spinner.stop()
            text, colour, earlier = outcome_summary(self.source)
            if not text:
                self.hide()
                return
            self._running_look(False)
            from html import escape
            weight = "bold" if colour else "normal"
            shown = (f"<span style='color:{colour}; font-weight:{weight}'>" if colour
                     else f"<span style='font-weight:{weight}'>") + escape(text) + "</span>"
            if earlier:
                shown += (f" <span style='color:{COLOURS['failed']}; font-weight:bold'>"
                          f"{escape(earlier)}</span>")
            self.label.setTextFormat(Qt.RichText)
            self.label.setText(shown)
            last = self.source.last()
            tip = [f"{last.at}  {last.text(full=True)}"]
            if last.detail.strip():
                tip.append(last.detail.strip()[:600])
            tip.append("click: open it; right-click: the last results")
            if earlier:
                tip.insert(1, f"and {earlier[1:]} before it, not yet looked at")
            self.setToolTip("\n\n".join(tip))
            self._relayout()
            self.show()
            return
        self._running_look(True)
        self.label.setTextFormat(Qt.PlainText)
        self.label.setText(summary(tasks))
        self.setToolTip("running:\n" + "\n".join(
            f"{name}  ({_clock(seconds)})" for name, seconds in tasks))
        if not self._ticker.isActive():
            self._ticker.start(1000)
            self.spinner.start()
        self._relayout()
        self.show()

    def _relayout(self) -> None:
        """Its new width taken by the bar: the status bar lays out its
        permanent widgets once, and a mark grown from "loading" to an
        outcome was squeezed back to the old width."""
        self.label.adjustSize()
        self.updateGeometry()
        bar = self.parentWidget()
        if bar is not None and bar.layout() is not None:
            bar.layout().invalidate()
            bar.layout().activate()

    def mousePressEvent(self, event) -> None:       # noqa: N802 (Qt's name)
        if self.source.tasks():
            return super().mousePressEvent(event)
        if event.button() == Qt.RightButton:
            self.results_menu().popup(event.globalPosition().toPoint())
        elif event.button() == Qt.LeftButton:
            self.source.open()

    def results_menu(self) -> QMenu:
        """The last outcomes, newest first; choosing one opens it."""
        menu = QMenu(self)
        menu.setAttribute(Qt.WA_DeleteOnClose)
        for outcome in reversed(self.source.outcomes):
            action = menu.addAction(outcome.line(),
                                    lambda o=outcome: self.source.open(o))
            action.setEnabled(outcome.open is not None)
        if self.source.outcomes:
            menu.addSeparator()
            menu.addAction("Clear", self.source.clear)
        return menu


def install_excepthook() -> None:
    """Errors nobody caught -- raised in a slot, where PySide hands them to
    `sys.excepthook` and the app goes on -- into the mark, in red, with the
    traceback behind a click; printed as before, so the diagnostic log has
    them.  Installed by the GUI's entry point (`app.main`), not `make_app`:
    a test's error must stay the test's."""
    import sys
    import traceback

    def hook(kind, error, tb) -> None:
        sys.__excepthook__(kind, error, tb)
        try:
            text = "".join(traceback.format_exception(kind, error, tb))
            message = str(error) or kind.__name__
            where = traceback.extract_tb(tb)[-1].name if tb is not None else ""

            def show():
                from .errors import details_window
                return details_window(None, "an error", message, text)
            activity().finish(f"error in {where}" if where else "an error", "failed",
                              detail=message, open=show)
        except Exception:                      # noqa: BLE001 -- a hook never raises
            pass
    sys.excepthook = hook
