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
"""

from __future__ import annotations

from typing import Dict, Hashable, Optional, Tuple

from PySide6.QtCore import QElapsedTimer, QObject, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPalette, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget


class Activity(QObject):
    """The tasks running now, by a key their owner chooses."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._tasks: Dict[Hashable, Tuple[str, QElapsedTimer]] = {}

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
    """The status bar's indicator: hidden while nothing runs."""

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
        self.refresh()

    def refresh(self) -> None:
        tasks = self.source.tasks()
        if not tasks:
            self._ticker.stop()
            self.spinner.stop()
            self.hide()
            return
        self.label.setText(summary(tasks))
        self.setToolTip("running:\n" + "\n".join(
            f"{name}  ({_clock(seconds)})" for name, seconds in tasks))
        if not self._ticker.isActive():
            self._ticker.start(1000)
            self.spinner.start()
        self.show()
