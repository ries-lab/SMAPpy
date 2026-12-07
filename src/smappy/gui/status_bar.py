"""The control window's status bar: a message line that says when it is cut.

The bar is the window's width, 380 px and up, and since 2026-11 carries the
running mark and *limit resources* at its right.  Qt's own message was
clipped at the first of them, with no "..." and no way to read the rest:
"saved /Users/ries/data/2026-" and a sentence about a missing fitter cut in
half.  So the message is drawn by a label of its own that elides it, shows
the whole of it on hover, and keeps the last `KEEP` messages -- a click
lists them, since a message goes after ten seconds.

Qt still holds the message (`showMessage`, its timeout, `currentMessage`,
`messageChanged`, the status tips of the menus): only where it is drawn
changes.  The label is the bar's first permanent widget, stretched, so Qt's
own drawing of the message has no room and is not done (`paintEvent`).
"""
from __future__ import annotations

import time
from typing import List, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QPainter
from PySide6.QtWidgets import (QLabel, QMenu, QSizePolicy, QStatusBar, QStyle,
                               QStyleOption, QWidget)

#: how many messages a click on the line lists
KEEP = 20


class MessageLine(QLabel):
    """One line, elided at the right, the whole of it in the tooltip."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full = ""
        self.history: List[Tuple[str, str]] = []        # (when, text), newest last
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(0)
        self.setTextFormat(Qt.PlainText)

    def say(self, text: str) -> None:
        self._full = text or ""
        if self._full.strip() and (not self.history or self.history[-1][1] != self._full):
            self.history = (self.history + [(time.strftime("%H:%M:%S"), self._full)])[-KEEP:]
        self._elide()

    def full_text(self) -> str:
        return self._full

    def _elide(self) -> None:
        metrics = self.fontMetrics()
        shown = metrics.elidedText(self._full, Qt.ElideRight, max(self.width() - 4, 0))
        super().setText(shown)
        cut = shown != self._full
        tip = self._full if cut else ""
        if self.history:
            tip = (tip + "\n\n" if tip else "") + "click: the last messages"
        self.setToolTip(tip)

    def resizeEvent(self, event) -> None:          # noqa: N802 (Qt's name)
        super().resizeEvent(event)
        self._elide()

    def mousePressEvent(self, event) -> None:       # noqa: N802 (Qt's name)
        if not self.history:
            return super().mousePressEvent(event)
        self.history_menu().popup(event.globalPosition().toPoint())

    def history_menu(self) -> QMenu:
        """The last messages, newest first; choosing one copies it."""
        menu = QMenu(self)
        menu.setAttribute(Qt.WA_DeleteOnClose)
        metrics = menu.fontMetrics()
        for when, text in reversed(self.history):
            line = metrics.elidedText(f"{when}  {text}", Qt.ElideRight, 600)
            action = menu.addAction(line, lambda t=text: QGuiApplication.clipboard().setText(t))
            action.setToolTip(text)
        menu.setToolTipsVisible(True)
        menu.addSeparator()
        menu.addAction("Clear", self._clear)
        return menu

    def _clear(self) -> None:
        self.history = []
        self._elide()


class MessageBar(QStatusBar):
    """A status bar whose message is drawn by `MessageLine`."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.message = MessageLine(self)
        self.addPermanentWidget(self.message, 1)
        self.messageChanged.connect(self.message.say)

    def message_room(self) -> int:
        """How wide a message may be before it is cut: the bar less what is
        shown at its right."""
        taken = sum(w.sizeHint().width() + 6 for w in self.findChildren(QWidget)
                    if w.parent() is self and w is not self.message and not w.isHidden()
                    and not w.isWindow())
        return max(self.width() - taken - 12, 0)

    def paintEvent(self, event) -> None:           # noqa: N802 (Qt's name)
        # the panel and its border only (the session's colour stripe is a
        # style sheet border, `ControlWindow` sets it); the message is the
        # line's to draw
        painter = QPainter(self)
        option = QStyleOption()
        option.initFrom(self)
        self.style().drawPrimitive(QStyle.PE_PanelStatusBar, option, painter, self)
