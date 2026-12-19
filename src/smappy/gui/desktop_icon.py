"""The desktop icon, offered once: at the first start, and from Preferences.

pip cannot make it: installing a wheel runs none of its code, by design.  So
the first start that finds no icon (`smappy.shortcut.exists`) asks once
whether to put one there, and never again whatever the answer -- the
config's ``desktop_icon_offered`` -- and Preferences > General has the
button for later.  Not on a window handed over from another (*Open in a new
window*), nor on the offscreen platform the tests run on, and not while
another window is asking something: it waits for that to be answered.

Every start also renews an icon whose Python no longer runs SMAPpy
(`start_repair`, `smappy.shortcut.repair`), on a thread of its own: it may
ask another Python a question, and the window waits for nothing.
"""
from __future__ import annotations

import threading
from typing import Optional

from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from .. import config, shortcut

OFFERED = "desktop_icon_offered"
DELAY_MS = 4000          # after the windows, a loading file and the update's report
RETRY_MS = 3000          # while another dialog is open
TRIES = 20


def due() -> bool:
    return not config.get(OFFERED, False) and not shortcut.exists()


def repair_quietly() -> None:
    """`shortcut.repair`, said in the output (the Mac launcher's log) and never raised: a
    thread's exception would only be printed anyway, without saying whose it was."""
    try:
        renewed = shortcut.repair()
        if renewed is not None:
            print(f"desktop icon renewed for this SMAPpy, its Python was gone: {renewed}")
    except Exception as error:
        print(f"desktop icon not renewed: {error}")


def start_repair() -> Optional[threading.Thread]:
    """Not on the offscreen platform, where the tests run: they write no desktop."""
    if QGuiApplication.platformName() == "offscreen":
        return None
    thread = threading.Thread(target=repair_quietly, name="desktop icon", daemon=True)
    thread.start()
    return thread


def make_icon(parent: Optional[QWidget]) -> Optional[str]:
    """Make it and say where, or say why not; the path, or None."""
    try:
        path = shortcut.make()
    except Exception as error:          # PowerShell refused, a read-only desktop
        QMessageBox.warning(parent, "Desktop icon", f"Could not make the icon: {error}")
        return None
    QMessageBox.information(parent, "Desktop icon",
                            f"SMAPpy's icon is on the desktop:\n{path}\n\n"
                            "Double-click it to start SMAPpy; drag it into the Dock or "
                            "taskbar to keep it there.")
    return str(path)


class FirstStartOffer(QObject):
    """The question, a few seconds after the first start; one per process."""

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.window = window
        self.tries = 0
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._ask)

    def start(self) -> None:
        if QGuiApplication.platformName() == "offscreen" or not due():
            return
        self.timer.start(DELAY_MS)

    def _ask(self) -> None:
        try:
            if QApplication.activeModalWidget() is not None and self.tries < TRIES:
                self.tries += 1
                self.timer.start(RETRY_MS)
                return
            if not due():
                return
            config.set(OFFERED, True)       # asked once, whatever the answer
            box = QMessageBox(QMessageBox.Question, "Desktop icon",
                              "Put an icon on the desktop that starts SMAPpy?",
                              QMessageBox.NoButton, self.window)
            box.setInformativeText("You can also make it later: Preferences > General.")
            make = box.addButton("Make icon", QMessageBox.AcceptRole)
            box.addButton("No, thanks", QMessageBox.RejectRole)
            box.setDefaultButton(make)
            box.exec()
            if box.clickedButton() is make:
                make_icon(self.window)
        except Exception as error:          # a timer's slot must not raise
            print(f"desktop icon: {error}")
